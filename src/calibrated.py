# -*- coding: utf-8 -*-
"""SPGCF calibrated validation candidate. Call set_options(**booleans) before each fit.

The five factors are independent and default to False. The candidate imports
the same verified feature-only graph operators as the archived SPGCF release.
The worker supplies train/validation inputs for each fit.
"""
import contextlib
import math
import os
import statistics
import time
import warnings
import sys
import hashlib
from pathlib import Path

os.environ['KMP_BLOCKTIME'] = '0'
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '4'
warnings.filterwarnings('ignore')

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from layers import (drop_linear, spmm as _original_spmm, LinearGlobalAttention,
                    LowPassRFA as _LowPassRFA, CoupledDirRFAConv as _CoupledDirRFAConv)
torch.set_num_threads(4)


OPTION_NAMES = (
    'opt1_balanced_psgf', 'opt2_focused_attn', 'opt3_decoupled_rfa',
    'opt4_debiased_spcl', 'opt5_signed_global_actor',
)
_OPTIONS = dict.fromkeys(OPTION_NAMES, False)


def set_options(**kw):
    """Replace all flags atomically. The next model gets a private copy."""
    global _OPTIONS
    unknown = set(kw).difference(OPTION_NAMES)
    if unknown or any(type(v) is not bool for v in kw.values()):
        raise ValueError('Expected Boolean option names: ' + ', '.join(OPTION_NAMES))
    _OPTIONS = {name: kw.get(name, False) for name in OPTION_NAMES}
    return _OPTIONS.copy()


def focus(x):
    positive = F.relu(x) + 1e-4
    power = positive.pow(3)
    length = torch.linalg.vector_norm(positive, dim=-1, keepdim=True)
    divisor = torch.linalg.vector_norm(power, dim=-1, keepdim=True) + 1e-6
    return (length / divisor) * power


class FocusedPolynomialLinearAttention(LinearGlobalAttention):
    """Keep the SPGCF projection names. Only the d by d KᵀV product is formed."""
    def __init__(self, d):
        super().__init__(d)
        del self.norm

    def forward(self, h):
        q, k = focus(self.q(h)), focus(self.k(h))
        v = self.v(h)
        den = (q @ k.sum(0)).unsqueeze(1).clamp_min(1e-6)
        attn_out = self.out((q @ (k.T @ v)) / den)
        return torch.sigmoid(self.att_gate_lin(h)) * attn_out


def signed_ridge(h, beta):
    """Mean second moment of unit rows. beta is the raw learnable logit."""
    h_u = F.normalize(h, p=2, dim=1).double()
    cov = (h_u.T @ h_u) / max(h_u.shape[0], 1)
    eye = torch.eye(cov.shape[0], device=h.device, dtype=cov.dtype)
    lam = (F.softplus(beta) / cov.shape[0]).double()
    x = torch.linalg.solve(cov + lam * eye, cov)
    return (h.double() @ x).to(h.dtype)


class _RelationOperator:
    def __init__(self, pairs, weights):
        self.pairs, self.weights = pairs, weights


def spmm(pair, x):
    if not isinstance(pair, _RelationOperator):
        return _original_spmm(pair, x)
    terms = [pair.weights[r] * _original_spmm(op, x) for r, op in enumerate(pair.pairs)]
    out = terms[0]
    for term in terms[1:]:
        out = out + term
    return out


class LowPassRFA(_LowPassRFA):
    def forward(self, x0, sym_sl, dp, training, use_rfa=True):
        if not isinstance(sym_sl, _RelationOperator):
            return super().forward(x0, sym_sl, dp, training, use_rfa=use_rfa)
        x = x0
        for ell in range(self.layers):
            prop = spmm(sym_sl, F.dropout(x, dp, training))
            if use_rfa:
                sup = (1.0 - self.alpha) * prop + self.alpha * x0
                beta_l = math.log(self.theta / (ell + 1.0) + 1.0)
                x = F.relu((1.0 - beta_l) * sup + beta_l * (sup @ self.weights[ell]))
            else:
                x = F.relu(prop @ self.weights[ell])
        return x


class CoupledDirRFAConv(_CoupledDirRFAConv):
    def __init__(self, outward, inward, learn_direction):
        nn.Module.__init__(self)
        if outward is not None:
            self.lin_out = outward
        if inward is not None:
            self.lin_in = inward
        if learn_direction:
            self.theta_dir = nn.Parameter(torch.tensor(0.5))

    def forward(self, h, out_op, in_op, directed=True, dir_alpha='learned'):
        if directed and dir_alpha == 1.0:
            return self.lin_out(spmm(out_op, h))
        if directed and dir_alpha == 0.0:
            return self.lin_in(spmm(in_op, h))
        if directed and dir_alpha == 0.5:
            return 0.5 * self.lin_out(spmm(out_op, h)) + 0.5 * self.lin_in(spmm(in_op, h))
        if not isinstance(out_op, _RelationOperator):
            return super().forward(h, out_op, in_op, directed=directed)
        if directed:
            a = torch.sigmoid(self.theta_dir)
            return a * self.lin_out(spmm(out_op, h)) + (1.0 - a) * self.lin_in(spmm(in_op, h))
        hs = spmm(out_op, h)
        return 0.5 * (self.lin_out(hs) + self.lin_in(hs))


def rms_blend(z_a, z_b, w_a):
    """Scale-invariant convex combination preserving relative class margins of both branches."""
    ra = z_a.detach().pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-4)
    rb = z_b.detach().pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-4)
    rm = 0.5 * (ra + rb)
    return w_a * (z_a * (rm / ra)) + (1.0 - w_a) * (z_b * (rm / rb))


@torch.no_grad()
def calibrate_rms_nll(g, l, valid):
    """Fit the scalar on the detached validation rows only.

    The two RMS endpoints are independent of the mixture. The NLL derivative
    is monotone; its derivative is the mean softmax variance of their
    difference. In the flat case the neutral 0.5 is also optimal.
    """
    if g.ndim != 2 or g.shape != l.shape or g.shape[0] == 0 or valid.shape != (g.shape[0],):
        raise ValueError('Expected matching validation logits and labels')
    a = rms_blend(g, l, 1.0).double()
    b = rms_blend(g, l, 0.0).double()
    delta = a - b
    # Subtract the true-class slope from all class slopes on each row.
    # This leaves softmax probabilities unchanged and simplifies the derivative.
    delta = delta - delta.gather(1, valid[:, None])
    if not bool(torch.isfinite(delta).all() and torch.isfinite(b).all()):
        raise ValueError('Nonfinite calibration logits')

    def derivative(w):
        return float((F.softmax(b + w * delta, dim=1) * delta).sum())

    if not bool(delta.any()):
        w = 0.5
    elif derivative(0.0) >= 0.0:
        w = 0.0
    elif derivative(1.0) <= 0.0:
        w = 1.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            if derivative(mid) < 0.0:
                lo = mid
            else:
                hi = mid
        w = 0.5 * (lo + hi)
    nll = float(F.cross_entropy(b + w * delta, valid))
    neutral = float(F.cross_entropy(b + 0.5 * delta, valid))
    return w, nll, neutral


def prepare_sage_operators(prep):
    """Mean aggregation for SAGE; leave every original spectral operator intact."""
    if 'sage_ops' in prep:
        return _cache_sage_edges(prep)
    import scipy.sparse as sparse
    from layers import csr_pair
    edges = prep['edge_index_ns'].cpu().numpy()
    n = prep['n']
    a = sparse.csr_matrix((np.ones(edges.shape[1], dtype=np.float32), (edges[0], edges[1])), shape=(n, n))
    a.data[:] = 1.0
    a.setdiag(0)
    a.eliminate_zeros()
    def mean_pair(matrix):
        degree = np.asarray(matrix.sum(1)).ravel()
        return csr_pair(sparse.diags(1.0 / np.maximum(degree, 1.0)) @ matrix)
    prep['sage_ops'] = {'out': mean_pair(a), 'in': mean_pair(a.T.tocsr()), 'sym': mean_pair(a.maximum(a.T))}
    return _cache_sage_edges(prep)


def _cache_sage_edges(prep):
    ops = prep['sage_ops']
    if 'sage_edges' not in prep or prep.get('_edge_owner') is not ops:
        prep['sage_edges'] = {key: _row_edges(ops[key]) for key in ('out', 'in', 'sym')}
        prep['_edge_owner'] = ops
    return ops


def _row_edges(pair):
    # As in spmm(pair, h), the output row receives the input column.
    # SAGE's loop-free CSR support is reused, not its mean weights.
    op = pair[0]
    ptr = op.crow_indices().long()
    send = op.col_indices().long()
    recv = torch.repeat_interleave(torch.arange(op.size(0), device=ptr.device),
                                   ptr[1:] - ptr[:-1], output_size=send.numel())
    return recv, send


def _gat_message(h, edges, linear, scorer):
    """Additive GAT with independent direction parameters and sparse row softmax."""
    recv, send = edges
    v = linear(h)
    scores = scorer(v)
    logits = F.leaky_relu(scores[:, 0].index_select(0, recv)
                          + scores[:, 1].index_select(0, send), negative_slope=0.2)
    # Only occupied rows enter the division. Each contains an exp(0) term.
    peak = logits.new_full((h.shape[0],), -torch.inf)
    peak.scatter_reduce_(0, recv, logits.detach(), reduce='amax', include_self=True)
    exp_score = (logits - peak.index_select(0, recv)).exp()
    denom = logits.new_zeros(h.shape[0]).index_add_(0, recv, exp_score)
    weights = exp_score / denom.index_select(0, recv)
    # Both forward and backward have O(|E|d) edge work. Empty rows get zero.
    messages = v.index_select(0, send) * weights[:, None]
    return torch.zeros_like(v).index_add_(0, recv, messages)


def _checkpoint_layer(self, block, hd):
    import torch
    from torch.utils.checkpoint import checkpoint
    if not self.training or not torch.is_grad_enabled():return block(hd)
    # Capture state for this particular layer. The CPU default RNG is managed
    # by checkpoint; P2's second independent dropout stream must also rewind.
    saved=self._p2_dropout_state.clone()
    @contextlib.contextmanager
    def replay():
        after_forward=self._p2_dropout_state
        self._p2_dropout_state=saved
        try:yield
        finally:self._p2_dropout_state=after_forward
    return checkpoint(block,hd,use_reentrant=False,preserve_rng_state=True,
        context_fn=lambda:(contextlib.nullcontext(),replay()))


def graph_protocol(prep, dropout=0.5):
    # Graph protocol. No names, labels, split masks or external regime table.
    n, d_in = prep['x'].shape
    nb = prep['moments'][:, 3] > 0.5
    rho_bar = float(prep['moments'][nb, 1].mean().item()) if bool(nb.any()) else 0.0
    het = bool(prep['directed']) or rho_bar < 0.06
    ratio = d_in / max(n, 1)
    abundant = not het and ratio < 0.20
    small = het and ratio > 2.5
    p = dropout if not het and not abundant else (0.0 if abundant else (0.20 if ratio >= 0.20 else 0.0))
    return het, abundant, small, 0.50 if small else p


def _skip_uniform(*shape):
    # Reproduce the CPU RNG advance without allocating an unused Parameter.
    torch.empty(shape).uniform_()


def _linear(active, nin, nout, bias=True):
    if active:
        return nn.Linear(nin, nout, bias=bias)
    _skip_uniform(nout, nin)
    if bias:
        _skip_uniform(nout)
    return None


def _gate(enabled):
    if enabled:
        return nn.Sequential(nn.Linear(10, 32), nn.SiLU(), nn.Linear(32, 3))
    _linear(False, 10, 32)
    _linear(False, 32, 3)
    return None


def _convs(dims, dh, active_depth, alpha, directed):
    layers = nn.ModuleList()
    for i, nin in enumerate(dims):
        active = i < active_depth
        outward = _linear(active and (not directed or alpha != 0.0), nin, dh)
        inward = _linear(active and (not directed or alpha != 1.0), nin, dh)
        if active:
            layers.append(CoupledDirRFAConv(outward, inward, directed and alpha == 'learned'))
    return layers


def _semantic_scorer(width):
    # No output bias: an additive constant cancels in the relation softmax.
    return nn.Sequential(nn.Linear(width, 16), nn.Tanh(), nn.Linear(16, 1, bias=False))


def _blend(parts, alpha):
    # No per-node dense N x N or edge-feature tensor.
    val = alpha[0] * parts[0]
    for j in range(1, len(parts)):
        val = val + alpha[j] * parts[j]
    return val


class CalibratedSPGCF(nn.Module):
    def __init__(self, in_dim, n_classes, K=10, hidden=64, dropout=0.5, dprate=0.5,
                 ablation='full', basis='mixture', gamma_init=0.55, beta_init=0.80,
                 relation_names=(), *, local_conv='dir_gcn', dir_alpha='learned',
                 dir_hidden=128, reg_tier='standard', relation_fusion='early_op', prep=None):
        super().__init__()
        if prep is None:
            raise ValueError("Pass prep=prep to construct only the graph's active modules")
        self.protocol = graph_protocol(prep, dropout)
        het, abundant, small, _ = self.protocol
        self.options = _OPTIONS.copy()
        self.balanced = self.options['opt1_balanced_psgf']
        self.focused = self.options['opt2_focused_attn']
        self.decoupled = self.options['opt3_decoupled_rfa']
        self.debiased = self.options['opt4_debiased_spcl']
        self.signed_global = self.options['opt5_signed_global_actor']
        if self.decoupled and small:
            dir_hidden = 64
        low = not (het or abundant)
        directed = bool(prep['directed']) and ablation != 'undirected'
        regularized = het and reg_tier == 'high_ego_reg'
        gcn = het and local_conv == 'dir_gcn'
        self.in_dim = in_dim
        self.n_classes = n_classes
        self.K = K
        self.d = hidden
        self.dp = dropout
        self.dprate = dprate
        self.ablation = ablation
        self.basis = basis
        self.m_hops = K if self.decoupled and K in (16, 32) else min(K, 5)
        if relation_fusion not in ('early_op', 'semantic_attn'):
            raise ValueError('Unsupported relation fusion method')
        self.relation_names = tuple(relation_names)
        if len(self.relation_names) != len(set(self.relation_names)):
            raise ValueError('Duplicate metapath name')
        self.semantic_names = self.relation_names if relation_fusion == 'semantic_attn' else ()
        self.relation_fusion = 'semantic_attn' if self.semantic_names else 'early_op'
        if self.relation_names and not self.semantic_names:
            self.relation_logits = nn.Parameter(torch.zeros(len(self.relation_names)))

        # ==================== VIEW G: DB-PSGF with a hidden-state attention residual ====================
        self.g_lin1 = nn.Linear(in_dim, hidden)
        self.g_psgf_head = _linear(low, hidden, n_classes)
        self.g_ms_head = _linear(not low, 3 * hidden, n_classes)
        attention = ablation != 'no_attention'
        self.g_att_in = _linear(attention, in_dim, hidden)
        if attention:
            attn_class = FocusedPolynomialLinearAttention if self.focused else LinearGlobalAttention
            self.global_attention = attn_class(hidden)
            with torch.no_grad():
                self.global_attention.k.weight.copy_(self.global_attention.q.weight)
                if not self.focused:
                    self.global_attention.out.weight.mul_(0.20)
        else:
            for _ in range(4):
                _skip_uniform(hidden, hidden)
        _linear(False, hidden, n_classes)  # unused historical logits head
        if not low and ablation != 'no_psgf':
            self.theta_g_post = nn.Parameter(torch.tensor(-0.2))
        if attention:
            self.theta_att_gate = nn.Parameter(torch.tensor(-2.0 if self.focused else -2.5))

        self.theta_beta = nn.Parameter(torch.full((4,), math.log(beta_init / (1.0 - beta_init))))
        self.family_logits = nn.Parameter(torch.zeros(4, 3))
        self.cheb_nodes = nn.Parameter(torch.ones(K + 1))
        self.theta_spec_mix = nn.Parameter(torch.tensor(0.0 if (self.balanced and not het) else 2.0))

        self.register_buffer('orders', torch.arange(K + 1, dtype=torch.float32))
        self.register_buffer('families', torch.stack([
            torch.ones(K + 1),
            (torch.arange(K + 1, dtype=torch.float32) + 1.0) / (K + 1.0),
            1.0 / (torch.arange(K + 1, dtype=torch.float32) + 1.0),
        ]))
        nodes = torch.cos((K - torch.arange(K + 1, dtype=torch.float32) + 0.5) * math.pi / (K + 1))
        dct = torch.stack([torch.cos(i * torch.acos(nodes)) for i in range(K + 1)]) * (2.0 / (K + 1))
        self.register_buffer('cheb_dct', dct)

        # ==================== VIEW L (1): High-Dim Homophilic K-Layer LowPassRFA ====================
        self.l_lin1 = _linear(low, in_dim, hidden)
        if low:
            self.l_low_rfa = LowPassRFA(hidden=hidden, layers=K, alpha=0.1, theta=0.5)
        else:
            for _ in range(K):
                _skip_uniform(hidden, hidden)
        self.l_low_head = _linear(low, hidden, n_classes)
        self.sa_lin1 = _linear(abundant, in_dim, hidden, bias=False)
        self.sa_gate = _gate(abundant)
        self.sa_head = _linear(abundant, 8 * hidden, n_classes)

        dh = 2 * hidden
        self.het_ego_lin = _linear(het, in_dim, hidden)
        self.het_high_lin = _linear(het, hidden, hidden)
        depth = min(2, self.m_hops) if small else self.m_hops
        dims = [in_dim] + [dh] * max(0, self.m_hops - 1)
        default_gcn = gcn and dir_hidden == dh
        layers = _convs(dims, dh, depth if default_gcn else 0, dir_alpha, directed)
        if default_gcn:
            self.dir_convs = layers
        self.dir_proj = _linear(default_gcn, dh, hidden)
        if not low and ablation != 'no_rfa':
            self.theta_gamma = nn.Parameter(torch.full((4,), math.log(gamma_init / (1.0 - gamma_init))))
        gate = _gate(het)
        if het:
            with torch.no_grad():
                gate[-1].weight.mul_(0.10)
                bias = [0.5, 0.0, 0.0] if self.decoupled and small else [0.2, 0.2, 1.0]
                gate[-1].bias.copy_(torch.tensor(bias))
            if not regularized:
                self.het_gate = gate
        self.het_head = _linear(default_gcn and not regularized, 2 * hidden + dh, n_classes)

        self.localsim_mlp = nn.Sequential(nn.Linear(9, 32), nn.SiLU(), nn.Linear(32, 1))
        # Restored for inference only. This scalar is never optimized by Adam.
        self.register_buffer('w_g_cal', torch.tensor(0.5))

        self.proj_global = nn.Sequential(nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, hidden))
        self.proj_local = nn.Sequential(nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, hidden))

        if local_conv not in ('dir_gcn', 'dir_sage', 'dir_gat_sep'):
            raise ValueError('Invalid local_conv')
        if isinstance(dir_alpha, bool) or dir_alpha not in ('learned', 0.0, 0.5, 1.0):
            raise ValueError('Invalid dir_alpha')
        widths = (64,) if self.decoupled and small else (128, 256)
        if type(dir_hidden) is not int or dir_hidden not in widths:
            raise ValueError('Invalid dir_hidden')
        if reg_tier not in ('standard', 'high_ego_reg'):
            raise ValueError('Invalid reg_tier')
        self.local_conv = local_conv
        self.dir_alpha = dir_alpha
        self.dir_hidden = dir_hidden
        self.reg_tier = reg_tier
        # Preserve the order of every original parameter and the main CPU RNG.
        # The three reference configurations each start at this fork's entry state.
        with torch.random.fork_rng(devices=[]):
            dh = dir_hidden
            jk_width = dh if local_conv == 'dir_gcn' else (self.m_hops + 1) * dh
            if gcn and dh != 2 * hidden:
                self.dir_convs = _convs([in_dim] + [dh] * (self.m_hops - 1), dh, depth, dir_alpha, directed)
                self.dir_proj = nn.Linear(dh, hidden)
                self.het_head = _linear(not regularized, 2 * hidden + dh, n_classes)
            if het and local_conv in ('dir_sage', 'dir_gat_sep'):
                self.dir_in_lin = nn.Linear(in_dim, dh)
                self.dir_in_norm = nn.LayerNorm(dh)
                self.dir_sage_convs = _convs([dh] * self.m_hops, dh, self.m_hops, dir_alpha, True)
                self.dir_self_lins = nn.ModuleList([nn.Linear(dh, dh) for _ in range(self.m_hops)])
                self.dir_lns = nn.ModuleList([nn.LayerNorm(dh) for _ in range(self.m_hops)])
                self.dir_sage_proj = nn.Linear((self.m_hops + 1) * dh, hidden)
                self.het_sage_head = _linear(not regularized, 2 * hidden + (self.m_hops + 1) * dh, n_classes)
            if het and local_conv == 'dir_gat_sep':
                for label, on in [('out', dir_alpha != 0.0), ('in', dir_alpha != 1.0)]:
                    scores = [_linear(on, dh, 2, bias=False) for _ in range(self.m_hops)]
                    if on:
                        setattr(self, 'dir_score_' + label, nn.ModuleList(scores))
                self.dir_ffn = nn.ModuleList([
                    nn.Sequential(nn.LayerNorm(dh), nn.Linear(dh, dh), nn.ReLU(), nn.Linear(dh, dh))
                    for _ in range(self.m_hops)
                ])
                self._p2_dropout_state = torch.get_rng_state()
            if regularized:
                self.het_regularized_ego_in = nn.Linear(in_dim, dh)
                self.het_regularized_ego_out = nn.Linear(dh, dh)
                _gate(False)  # the original fork consumed gate initialization draws
                self.het_regularized_gate = gate
                with torch.no_grad():
                    if not (self.decoupled and small):
                        self.het_regularized_gate[-1].bias.zero_()
                self.het_regularized_head = nn.Linear(dh + hidden + jk_width, n_classes)

        if self.semantic_names:
            # Identical initial backbone and dropout stream to the release model.
            with torch.random.fork_rng(devices=[]):
                width = self.d + self.n_classes
                self.semantic_g = _semantic_scorer(width)
                self.semantic_l = _semantic_scorer(width)

        # All additional draws are isolated from the original dropout stream.
        if any(self.options.values()):
            with torch.random.fork_rng(devices=[]):
                if self.balanced and not het and ablation != 'no_psgf' and basis == 'mixture':
                    self.theta_rho = nn.Parameter(torch.tensor(math.log(math.expm1(0.50))))
                if self.balanced and het:
                    self.g_ms_weights = nn.Parameter(torch.zeros(3))
                if self.focused and attention:
                    self.global_attention.att_gate_lin = nn.Linear(hidden, hidden)
                if self.decoupled and gcn:
                    self.dir_ln = nn.ModuleList([nn.LayerNorm(dh, elementwise_affine=False)
                                                 for _ in self.dir_convs])
                    # Initially match the row scale of the old directed hidden states.
                    self.dir_scale = nn.Parameter(torch.full((depth, dh), 1.0 / math.sqrt(dh)))
                if self.signed_global and het and attention:
                    self.theta_ridge_beta = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))
                    self.theta_ridge_gate = nn.Parameter(torch.tensor(-1.5))

    def _p2_dropout(self, x, base_width=0, probability=0.20):
        # Preserve the original CPU RNG draws for all unchanged training operations.
        # Keep the old dropout shape on the main stream, using the forked stream
        # for extra channels and the new FFN residual.
        if not self.training:
            return x
        if base_width:
            base = F.dropout(x[:, :base_width].contiguous(), probability, True)
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self._p2_dropout_state)
            extra = F.dropout(x[:, base_width:].contiguous(), probability, True)
            self._p2_dropout_state = torch.get_rng_state()
        return torch.cat((base, extra), 1) if base_width else extra

    def series_weights(self):
        beta = 0.88 * torch.sigmoid(self.theta_beta)
        if self.basis == 'mixture':
            cs = F.softmax(self.family_logits, dim=1) @ self.families
        else:
            idx = {'geometric': 0, 'binomial': 1, 'logarithmic': 2}[self.basis]
            cs = self.families[idx].unsqueeze(0).expand(4, -1)
        raw = cs * (beta[:, None] ** self.orders[None, :])
        return raw / raw.sum(dim=1, keepdim=True).clamp_min(1e-6), beta

    def _db_psgf_propagate(self, z, prep, weights0):
        sym_sl = prep['ops']['sym_sl']
        neg_sym_nl = prep['ops']['neg_sym_nl']
        K = self.K
        cur = z
        out_ps = weights0[0] * cur
        for k in range(1, K + 1):
            cur = spmm(sym_sl, cur)
            out_ps = out_ps + weights0[k] * cur
        if self.basis != 'mixture':
            return out_ps
        co = self.cheb_dct @ F.relu(self.cheb_nodes)
        if self.balanced and not self.protocol[0]:
            rho = F.softplus(self.theta_rho)
            co = co / (1.0 + self.orders).pow(rho)
        t0 = z
        t1 = spmm(neg_sym_nl, z)
        out_ch = 0.5 * co[0] * t0 + co[1] * t1
        for k in range(2, K + 1):
            t2 = 2.0 * spmm(neg_sym_nl, t1) - t0
            out_ch = out_ch + co[k] * t2
            t0, t1 = t1, t2
        sm = torch.sigmoid(self.theta_spec_mix)
        return (1.0 - sm) * out_ps + sm * out_ch

    def forward(self, prep, confidence=None):
        if not self.semantic_names:
            return self._forward_view(prep, confidence)
        if tuple(prep["relation_names"]) != self.semantic_names:
            raise ValueError("Metapath order differs from the model binding.")
        # Pass the unmodified features, confidence, and label-free moments.
        # Only the CSR operator bank changes between metapaths.
        def one(name):
            return self._forward_view(
                dict(prep, ops=prep["relation_ops"][name]), confidence)

        # CPU worker. Replay one identical dropout realization per metapath.
        # Additional paths leave the CPU RNG at the end of the first pass.
        initial = torch.get_rng_state() if self.training else None
        paths = [one(self.semantic_names[0])]
        for name in self.semantic_names[1:]:
            if initial is None:
                paths.append(one(name))
            else:
                with torch.random.fork_rng(devices=[]):
                    torch.set_rng_state(initial)
                    paths.append(one(name))

        def mix(head, z_key, logits_key):
            # Each node's feature consists of its normalized contrastive
            # representation plus its class channels after propagation. The
            # scorer is shared across relations, with no access to labels.
            zs = [p[z_key] for p in paths]
            logits = [p[logits_key] for p in paths]
            scores = [head(torch.cat((z, h), dim=1)).mean()
                      for z, h in zip(zs, logits)]
            alpha = torch.softmax(torch.stack(scores), dim=0)
            return alpha, F.normalize(_blend(zs, alpha), dim=1), _blend(logits, alpha)

        ag, zg, global_logits = mix(self.semantic_g, "z_global", "logits_psgf")
        al, zl, local_logits = mix(self.semantic_l, "z_local", "logits_l")
        first = paths[0]
        # All relations share the same fusion rule. Calibrate only after
        # the two separate semantic reductions.
        merged = rms_blend(global_logits, local_logits, first["w_g"])
        embedding = None
        if not self.training:
            g = _blend([p["embedding"][:, :self.d] for p in paths], ag)
            l = _blend([p["embedding"][:, self.d:] for p in paths], al)
            embedding = torch.cat((F.normalize(g, dim=1), F.normalize(l, dim=1)), dim=1)
        return dict(logits=merged, logits_g=global_logits, logits_psgf=global_logits,
                    logits_l=local_logits, z_global=zg, z_local=zl,
                    polarity=first["polarity"], w_g=first["w_g"], w_att=first["w_att"],
                    attention_input=_blend([p["attention_input"] for p in paths], ag),
                    embedding=embedding, relation_weights=torch.stack((ag, al)))

    def _forward_view(self, prep, confidence=None):
        if self.relation_names and not self.semantic_names:
            relation_weights = F.softmax(self.relation_logits, dim=0)
            prep = dict(prep)
            prep['ops'] = {
                key: _RelationOperator([prep['relation_ops'][r][key] for r in self.relation_names], relation_weights)
                for key in ('sym_sl', 'sym_nl', 'neg_sym_nl', 'high', 'out', 'in')
            }
        else:
            relation_weights = None
        x = prep['x']
        xp = prep['x_pack']
        n = prep['n']
        raw_directed = bool(prep['directed'])
        directed = raw_directed and (self.ablation != 'undirected')
        use_rfa = (self.ablation != 'no_rfa')
        use_psgf = (self.ablation != 'no_psgf')
        use_attn = (self.ablation != 'no_attention')
        if confidence is None:
            confidence = x.new_ones(n)

        ls_in = torch.cat([prep['moments'], confidence.unsqueeze(1)], dim=1)
        phi = self.localsim_mlp(ls_in).squeeze(1)
        polarity = torch.tanh(4.5 * prep['moments'][:, 1] + 0.30 * torch.tanh(phi))
        gate_in = torch.cat([prep['moments'], phi.unsqueeze(1), polarity.unsqueeze(1)], dim=1)
        weights, beta = self.series_weights()
        gammas = torch.sigmoid(self.theta_gamma) if hasattr(self, 'theta_gamma') else None

        sym_sl = prep['ops']['sym_sl']
        sym_nl = prep['ops']['sym_nl']
        high_op = prep['ops']['high']

        het_regime, sample_abundant, small_hd_het, p_in_g = self.protocol
        regularized_het = het_regime and self.reg_tier == 'high_ego_reg'
        if small_hd_het or regularized_het:
            p_in_g = 0.50

        # The same backbone supplies the classifier and global SPCL projection.
        h_g0 = F.relu(drop_linear(xp, self.g_lin1, p_in_g, self.training))
        parallel = self.focused and use_attn
        ridge_stats = {}
        if use_attn:
            h_a0 = F.relu(drop_linear(xp, self.g_att_in, p_in_g, self.training))
            if use_psgf and not het_regime:
                att_tokens = spmm(sym_sl, spmm(sym_sl, h_a0))
            elif use_psgf and het_regime and not self.focused:
                att_tokens = 0.5 * h_a0 + 0.5 * spmm(sym_nl, h_a0)
            else:
                att_tokens = h_a0
            att_in = F.dropout(att_tokens, 0.40, self.training)
            h_att = F.relu(self.global_attention(att_in))
            w_att = torch.sigmoid(self.theta_att_gate) if self.focused else 0.25 * torch.sigmoid(self.theta_att_gate)
            residual = w_att * h_att
            h_glob = h_g0 + residual
        else:
            att_in = h_g0
            w_att = h_g0.new_tensor(0.0)
            h_glob = h_g0

        if not het_regime and not sample_abundant:
            # ==================== REGIME 1: High-Dim Homophilic ====================
            # Classify the parallel residual through the same bias-free weight,
            # so no attention term is diffused by the final K-order propagation.
            h_spec = h_g0 if parallel else h_glob
            z_psgf_raw = self.g_psgf_head(F.dropout(h_spec, self.dp, self.training))
            logits_psgf = self._db_psgf_propagate(F.dropout(z_psgf_raw, self.dprate, self.training), prep, weights[0]) if use_psgf else z_psgf_raw

            if parallel:
                logits_att = F.linear(F.dropout(h_att, self.dp, self.training), self.g_psgf_head.weight)
                logits_psgf = rms_blend(logits_psgf, logits_att, 1.0 - w_att)
            h0_l = F.relu(drop_linear(xp, self.l_lin1, self.dp, self.training))
            h_low = self.l_low_rfa(h0_l, sym_sl, self.dp, self.training, use_rfa=use_rfa)
            logits_l = self.l_low_head(F.dropout(h_low, self.dp, self.training))

            h_loc_proj = h_low

        elif sample_abundant:
            # ==================== REGIME 2: Sample-Abundant Homophilic ====================
            h_spec = h_g0 if parallel else h_glob
            if use_psgf:
                g_s1 = spmm(sym_nl, h_spec)
                g_s2 = spmm(sym_nl, g_s1)
            else:
                g_s1 = g_s2 = h_spec
            g_ms = torch.cat([F.normalize(h_spec, p=2, dim=1), F.normalize(g_s1, p=2, dim=1), F.normalize(g_s2, p=2, dim=1)], dim=1)
            z_g0 = self.g_ms_head(F.dropout(g_ms, 0.50, self.training))
            if use_psgf:
                z_g_prop = self._db_psgf_propagate(F.dropout(z_g0, 0.20, self.training), prep, weights[0])
                a_post = torch.sigmoid(self.theta_g_post)
                logits_psgf = (1.0 - a_post) * z_g0 + a_post * z_g_prop
            else:
                logits_psgf = z_g0

            if parallel:
                # Match the unit-length channels of this classifier.
                head = self.g_ms_head.weight[:, :self.d]
                logits_att = F.linear(F.dropout(F.normalize(h_att, dim=1), self.dp, self.training), head)
                logits_psgf = rms_blend(logits_psgf, logits_att, 1.0 - w_att)

            h0 = F.relu(drop_linear(xp, self.sa_lin1, 0.0, self.training))
            l1 = spmm(sym_nl, h0)
            h1 = spmm(high_op, h0)
            if use_rfa:
                l2 = spmm(sym_nl, (1.0 - 0.20 * gammas[0]) * l1 + 0.20 * gammas[0] * h0)
                l3 = spmm(sym_nl, (1.0 - 0.25 * gammas[0]) * l2 + 0.25 * gammas[0] * h0)
                h2 = spmm(high_op, (1.0 - gammas[1]) * h0 - gammas[1] * h1)
                lh = spmm(sym_nl, h1)
                hl = spmm(high_op, l1)
            else:
                l2 = spmm(sym_nl, l1)
                l3 = spmm(sym_nl, l2)
                h2 = spmm(high_op, h1)
                lh = l2
                hl = h2
            sg = F.softmax(self.sa_gate(gate_in), dim=-1)
            rfa_mix = sg[:, 0:1] * F.normalize(h0, p=2, dim=1) + sg[:, 1:2] * F.normalize(l3, p=2, dim=1) + sg[:, 2:3] * F.normalize(h2, p=2, dim=1)
            sa_cat = torch.cat([
                F.normalize(h0, p=2, dim=1), F.normalize(l1, p=2, dim=1),
                F.normalize(l2, p=2, dim=1), F.normalize(l3, p=2, dim=1),
                F.normalize(h1, p=2, dim=1), F.normalize(lh, p=2, dim=1),
                F.normalize(hl, p=2, dim=1), F.normalize(rfa_mix, p=2, dim=1),
            ], dim=1)
            logits_l = self.sa_head(F.dropout(sa_cat, 0.50, self.training))
            h_loc_proj = rfa_mix

        else:
            # ==================== REGIME 3: Directed / Heterophilic ====================
            h_spec = h_g0 if parallel else h_glob
            if use_psgf:
                g_s1 = spmm(sym_nl, h_spec)
                g_s2 = spmm(sym_nl, g_s1)
            else:
                g_s1 = g_s2 = h_spec
            channels = [F.normalize(h_spec, p=2, dim=1), F.normalize(g_s1, p=2, dim=1), F.normalize(g_s2, p=2, dim=1)]
            if self.balanced:
                soft = 3.0 * F.softmax(self.g_ms_weights, dim=0)
                channels = [soft[j] * h for j, h in enumerate(channels)]
            g_ms = torch.cat(channels, dim=1)
            z_g0 = self.g_ms_head(F.dropout(g_ms, 0.40, self.training))
            if use_psgf:
                z_g_prop = self._db_psgf_propagate(F.dropout(z_g0, 0.25, self.training), prep, weights[0])
                a_post = 0.4 * torch.sigmoid(self.theta_g_post)
                logits_psgf = (1.0 - a_post) * z_g0 + a_post * z_g_prop
            else:
                logits_psgf = z_g0

            if parallel:
                head = self.g_ms_head.weight[:, :self.d]
                logits_att = F.linear(F.dropout(F.normalize(h_att, dim=1), self.dp, self.training), head)
                logits_psgf = rms_blend(logits_psgf, logits_att, 1.0 - w_att)
            if self.signed_global and use_attn:
                # Regime 3 uses the first feature block of the existing classifier.
                ridge_dp = 0.50 if (small_hd_het or regularized_het) else 0.40
                head = self.g_ms_head.weight[:, :self.d]
                z0_feat = F.linear(F.dropout(F.normalize(h_a0, dim=1), ridge_dp, self.training), head)
                z = z0_feat
                for _ in range(2):
                    z_u = F.normalize(z, p=2, dim=1).double()
                    cov = (z_u.T @ z_u) / max(n, 1)
                    lam = (F.softplus(self.theta_ridge_beta) / cov.shape[0]).double()
                    eye = torch.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)
                    x_ridge = torch.linalg.solve(cov + lam * eye, cov)
                    z = 0.5 * z + 0.5 * (z.double() @ x_ridge).to(z.dtype) + 0.2 * z0_feat
                logits_psgf = rms_blend(logits_psgf, z, 1.0 - torch.sigmoid(self.theta_ridge_gate))
                if not self.training:
                    with torch.no_grad():
                        base_norm = torch.linalg.vector_norm(z0_feat.double()).clamp_min(1e-12)
                        ridge_stats = {
                            'ridge_relative_change': torch.linalg.vector_norm(z.double() - z0_feat.double()) / base_norm,
                            'ridge_beta': F.softplus(self.theta_ridge_beta), 'ridge_lambda': lam.detach(),
                            'ridge_gate': torch.sigmoid(self.theta_ridge_gate),
                        }

            h_ego = F.normalize(F.relu(drop_linear(xp, self.het_ego_lin, p_in_g, self.training)), p=2, dim=1)
            cur_h = spmm(high_op, h_ego)
            cum_h = torch.zeros_like(h_ego)
            acc_h = cur_h
            for k in range(2, self.m_hops + 1):
                if use_rfa:
                    cum_h = cum_h + cur_h
                    cur_h = spmm(high_op, (1.0 - gammas[1]) * h_ego - gammas[1] * cum_h)
                else:
                    cur_h = spmm(high_op, cur_h)
                acc_h = acc_h + (0.6 ** (k - 1)) * cur_h
            h_high = F.normalize(F.relu(self.het_high_lin(F.dropout(acc_h, 0.25, self.training))), p=2, dim=1)

            if regularized_het:
                ego0 = F.relu(drop_linear(xp, self.het_regularized_ego_in, 0.50, self.training))
                ego1 = self.het_regularized_ego_out(F.dropout(ego0, 0.50, self.training))
                h_ego = F.normalize(F.relu(ego0 + ego1), p=2, dim=1)

            out_op = prep['ops']['out'] if directed else sym_nl
            in_op = prep['ops']['in'] if directed else sym_nl
            if self.local_conv in ('dir_sage', 'dir_gat_sep'):
                sage_ops = prepare_sage_operators(prep)
                out_op = sage_ops['out'] if directed else sage_ops['sym']
                in_op = sage_ops['in'] if directed else sage_ops['sym']
            if self.local_conv == 'dir_gat_sep':
                edges = prep['sage_edges']
                out_edges = edges['out' if directed else 'sym']
                in_edges = edges['in' if directed else 'sym']
                hd = self._p2_dropout(F.relu(self.dir_in_norm(self.dir_in_lin(x))), 2 * self.d)
                dir_xs = [hd]
                for ell in range(self.m_hops):
                    # Bind the layer index now. Backward replays layers in reverse.
                    def _block(hd, ell=ell):
                        conv = self.dir_sage_convs[ell]
                        z = self.dir_lns[ell](hd)
                        alpha = self.dir_alpha
                        if alpha == 1.0:
                            msg = _gat_message(z, out_edges, conv.lin_out, self.dir_score_out[ell])
                        elif alpha == 0.0:
                            msg = _gat_message(z, in_edges, conv.lin_in, self.dir_score_in[ell])
                        else:
                            if alpha == 'learned':
                                alpha = torch.sigmoid(conv.theta_dir)
                            msg_out = _gat_message(z, out_edges, conv.lin_out, self.dir_score_out[ell])
                            msg_in = _gat_message(z, in_edges, conv.lin_in, self.dir_score_in[ell])
                            msg = alpha * msg_out + (1.0 - alpha) * msg_in
                        update = self._p2_dropout(F.relu(self.dir_self_lins[ell](z) + msg), 2 * self.d)
                        hd = hd + update if use_rfa else update
                        ff = self._p2_dropout(self.dir_ffn[ell](hd))
                        hd = hd + ff if use_rfa else ff
                        return hd
                    hd = _checkpoint_layer(self, _block, hd)
                    dir_xs.append(hd)
                h_dir_jk = torch.cat(dir_xs, dim=1)
            elif self.local_conv == 'dir_sage':
                hd = F.dropout(F.relu(self.dir_in_norm(self.dir_in_lin(x))), 0.20, self.training)
                dir_xs = [hd]
                for ell in range(self.m_hops):
                    conv = self.dir_sage_convs[ell]
                    alpha = self.dir_alpha
                    if alpha == 'learned':
                        alpha = torch.sigmoid(conv.theta_dir)
                        msg = alpha * conv.lin_out(spmm(out_op, hd)) + (1.0 - alpha) * conv.lin_in(spmm(in_op, hd))
                    elif alpha == 1.0:
                        msg = conv.lin_out(spmm(out_op, hd))
                    elif alpha == 0.0:
                        msg = conv.lin_in(spmm(in_op, hd))
                    else:
                        msg = alpha * conv.lin_out(spmm(out_op, hd)) + (1.0 - alpha) * conv.lin_in(spmm(in_op, hd))
                    h_upd = F.relu(self.dir_self_lins[ell](hd) + msg)
                    h_update = F.dropout(h_upd, 0.20, self.training)
                    hd = self.dir_lns[ell](hd + h_update if use_rfa else h_update)
                    dir_xs.append(hd)
                h_dir_jk = torch.cat(dir_xs, dim=1)
            else:
                dir_input = F.dropout(x, 0.50, self.training) if (small_hd_het or regularized_het) else x
                hd = F.relu(self.dir_convs[0](dir_input, out_op, in_op, directed=directed, dir_alpha=self.dir_alpha))
                if self.decoupled:
                    hd = self.dir_ln[0](hd) * self.dir_scale[0]
                elif use_rfa:
                    hd = F.normalize(hd, p=2, dim=1)
                hd0 = hd
                dir_xs = [hd]
                dir_depth = min(2, len(self.dir_convs)) if small_hd_het else len(self.dir_convs)
                for ell in range(1, dir_depth):
                    hd_next = self.dir_convs[ell](hd, out_op, in_op, directed=directed, dir_alpha=self.dir_alpha)
                    if self.decoupled:
                        if use_rfa:
                            a_r = 0.50 * gammas[2]
                            hd_next = (1.0 - a_r) * hd_next + a_r * hd0
                        hd = self.dir_ln[ell](F.relu(hd_next)) * self.dir_scale[ell]
                    elif use_rfa:
                        hd = F.normalize(F.relu((1.0 - 0.10 * gammas[2]) * hd_next + 0.10 * gammas[2] * hd0), p=2, dim=1)
                    else:
                        hd = F.relu(hd_next)
                    dir_xs.append(hd)
                if getattr(self, 'capture_dir_xs', False) and not torch.is_grad_enabled():
                    self.last_dir_xs = tuple(h.detach() for h in dir_xs)
                h_dir_jk = torch.stack(dir_xs, dim=0).amax(dim=0)

            gate = self.het_regularized_gate if regularized_het else self.het_gate
            hg = F.softmax(gate(gate_in), dim=-1)
            if regularized_het:
                l_het_cat = torch.cat([hg[:, 0:1] * h_ego, hg[:, 1:2] * h_high, hg[:, 2:3] * h_dir_jk], dim=1)
            elif small_hd_het:
                l_het_cat = torch.cat([1.5 * hg[:, 0:1] * h_ego, hg[:, 1:2] * h_high, hg[:, 2:3] * h_dir_jk], dim=1)
            else:
                l_het_cat = torch.cat([hg[:, 0:1] * h_ego, hg[:, 1:2] * h_high, (2.0 * hg[:, 2:3]) * h_dir_jk], dim=1)
            if regularized_het:
                head = self.het_regularized_head
            else:
                head = self.het_head if self.local_conv == 'dir_gcn' else self.het_sage_head
            head_p = 0.50 if (small_hd_het or regularized_het) else 0.20
            if self.local_conv == 'dir_gat_sep':
                old_width = 2 * self.d * (self.m_hops + 2)
                logits_l = head(self._p2_dropout(l_het_cat, old_width, head_p))
            else:
                logits_l = head(F.dropout(l_het_cat, head_p, self.training))
            h_loc_proj = (self.dir_proj if self.local_conv == 'dir_gcn' else self.dir_sage_proj)(h_dir_jk)

        # One shared classification head for both the spectral and parallel signals.
        logits_g = logits_psgf

        # Fixed train-time weight. The checkpoint stores the selected value for inference.
        w_g = logits_g.new_tensor(0.5) if self.training else self.w_g_cal
        logits = rms_blend(logits_g, logits_l, w_g)

        zg = F.normalize(self.proj_global(h_glob), dim=1)
        zl = F.normalize(self.proj_local(h_loc_proj), dim=1)
        return {
            'logits': logits, 'logits_g': logits_g, 'logits_psgf': logits_psgf,
            'logits_l': logits_l, 'z_global': zg, 'z_local': zl, 'polarity': polarity,
            'w_g': w_g, 'w_att': w_att, 'attention_input': att_in,
            'embedding': torch.cat([F.normalize(h_glob, dim=1), F.normalize(h_loc_proj, dim=1)], dim=1) if not self.training else None,
            'relation_weights': relation_weights, **ridge_stats,
        }


@torch.no_grad()
def negative_pair_weights(anc, tr, y, ema_probs, epoch):
    """Diagonal is positive. Gather labels exclusively at training indices."""
    train = tr[anc]
    both = train[:, None] & train[None, :]
    labels = torch.full_like(anc, -1)
    labels[train] = y[anc[train]]
    if (labels[train] < 0).any():
        raise ValueError('Missing training label')
    weights = torch.ones(both.shape, dtype=torch.float32, device=anc.device)
    if epoch >= 20:
        if ema_probs is None:
            raise ValueError('Debiasing requires the prediction EMA from epoch 20')
        p = ema_probs.detach()[anc]
        weights = torch.where(both, weights, (1.0 - p @ p.T).clamp(0, 1))
    weights.masked_fill_(both & (labels[:, None] == labels[None, :]), 0.0)
    weights.fill_diagonal_(1.0)
    return weights


def edge_quantile(epoch, epochs):
    return 0.50 + 0.35 * ((epoch - 1) / max(1, epochs - 1))


def edge_residual(cos_e, pol):
    """Squared one-sided polarity violation for both optimization and diagnostics."""
    return torch.where(pol >= 0.0, F.relu(pol - cos_e), F.relu(cos_e - pol)).square()


@torch.no_grad()
def edge_weights(e_err, epoch, epochs):
    """Per-batch HC-SPCL weight. Ties at the quantile receive unit weight."""
    if not e_err.numel():
        return e_err.detach().clone()
    cost = e_err.detach() + 0.25
    edge_pace = torch.quantile(cost, edge_quantile(epoch, epochs))
    return (edge_pace / cost).clamp(0.0, 1.0)


def symmetric_infonce(zg, zl, tau=0.35, *, negative_weights=None):
    targets = torch.arange(zg.shape[0], device=zg.device)
    sc_g2l = (zg @ zl.detach().T) / tau
    sc_l2g = (zl @ zg.detach().T) / tau
    if negative_weights is not None:
        # Weighted negatives in the softmax denominator. A weight of zero
        # is an exact exclusion, while the positive always has log weight 0.
        log_w = negative_weights.detach().log()
        sc_g2l = sc_g2l + log_w
        sc_l2g = sc_l2g + log_w.T
    return 0.5 * (F.cross_entropy(sc_g2l, targets, reduction='none')
                  + F.cross_entropy(sc_l2g, targets, reduction='none'))


@torch.no_grad()
def _candidate_diagnostics(model, epoch, epochs):
    info = {'dir_hidden_effective': model.dir_hidden, 'm_hops': model.m_hops,
            'dir_depth': len(getattr(model, 'dir_convs', getattr(model, 'dir_sage_convs', ())))}
    if hasattr(model, 'dir_scale'):
        info['rfa_residual_cap'] = 0.50
        info['rfa_residual_effective'] = (float(0.50 * torch.sigmoid(model.theta_gamma[2]))
                                           if hasattr(model, 'theta_gamma') else 0.0)
    if hasattr(model, 'theta_rho'):
        info['order_decay_rho'] = float(F.softplus(model.theta_rho))
    if model.ablation != 'no_psgf':
        info['chebyshev_mix'] = float(torch.sigmoid(model.theta_spec_mix))
    if hasattr(model, 'g_ms_weights'):
        soft = F.softmax(model.g_ms_weights, dim=0)
        info['g_ms_weights'] = soft.tolist()
        info['g_ms_multipliers'] = (3.0 * soft).tolist()
    if hasattr(model, 'dir_scale'):
        info['dir_scale_l2'] = model.dir_scale.norm(dim=-1).tolist()
    if hasattr(model, 'theta_ridge_beta'):
        info['ridge_beta'] = float(F.softplus(model.theta_ridge_beta))
        if model.protocol[0]:
            info['ridge_lambda'] = float((F.softplus(model.theta_ridge_beta) / model.n_classes).double())
        else:
            info['ridge_lambda'] = info['ridge_beta'] / model.d
        info['ridge_gate'] = float(torch.sigmoid(model.theta_ridge_gate))
    if model.debiased and model.ablation not in ('naive_spcl', 'no_spcl'):
        info['edge_quantile'] = edge_quantile(epoch, epochs)
    return info


def ema_enabled(ablation, epoch):
    return ablation not in ('no_spcl', 'naive_spcl') and epoch >= 20


def _accuracy_percent(logits, labels, mask):
    return float((logits[mask].argmax(1) == labels[mask]).float().mean() * 100.0)


def eval_golden(prep, ablation='full', K_override=None, splits=range(10), epochs=550, patience=130,
                *, basis='mixture', gamma_init=0.55, beta_init=0.80, tau=0.35,
                pace_start=0.5, pace_end=4.0, seed_base=20261201,
                split_callback=None, validation_metric_fn=None, validation_calibrator=None, epoch_callback=None,
                local_conv='dir_gcn', dir_alpha='learned', dir_hidden=128, reg_tier='standard', relation_fusion='early_op', model_factory=None):
    """Train independently seeded folds, select only by validation, restore best state.

    split_callback(record, model, best_confidence) runs after selection is complete.
    validation_metric_fn(logits, labels, mask) returns the selected metric in percent.
    validation_calibrator(g_va, l_va) encloses isolated targets and returns
    (weight, calibrated NLL, neutral NLL). It cannot update model weights.
    The return value is the historical five-item validation summary tuple.
    """
    if epochs < 1 or tau <= 0 or pace_start <= 0 or pace_end < pace_start:
        raise ValueError('Invalid epochs, temperature or pace range')
    metric_fn = validation_metric_fn or _accuracy_percent
    K = K_override if K_override is not None else prep['K']
    vals, gs, ls = [], [], []
    n = prep['n']
    ei = prep['edge_index_ns']
    het_reg, sa_reg, small_hd_het, inherited_dropout = graph_protocol(prep)
    regularized_het = het_reg and reg_tier == 'high_ego_reg'
    pol_th = 0.35 if het_reg else 0.18
    w_pos_sm = 0.10 if het_reg else 0.60
    w_co = 0.10 if het_reg else 0.30

    for s in splits:
        tr, va, y = prep['masks'][s]
        unl = ~tr
        seed = seed_base + s
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = (model_factory or CalibratedSPGCF)(prep['d'], prep['num_classes'], K=K, hidden=64, dropout=0.5, dprate=0.5,
                              ablation=ablation, basis=basis, gamma_init=gamma_init, beta_init=beta_init,
                              relation_names=prep.get('relation_names', ()), prep=prep,
                              local_conv=local_conv, dir_alpha=dir_alpha, dir_hidden=dir_hidden, reg_tier=reg_tier,
                              relation_fusion=relation_fusion)

        g_lin_p, g_attn_p, g_spec_p, l_base_p, l_dir_p, l_conv_p, spcl_p = [], [], [], [], [], [], []
        for name, p in model.named_parameters():
            if model.focused and name == 'theta_att_gate':
                g_attn_p.append(p)
            elif het_reg and name.startswith('theta_ridge_'):
                g_spec_p.append(p)
            elif name.startswith(('global_attention.', 'g_att_in', 'theta_ridge_')):
                g_attn_p.append(p)
            elif name.startswith(('g_lin1', 'g_psgf_head', 'g_ms_head')):
                g_lin_p.append(p)
            elif name.startswith(('theta_g_post', 'theta_beta', 'family_logits', 'cheb_nodes', 'theta_spec_mix', 'theta_rho', 'g_ms_weights')):
                g_spec_p.append(p)
            elif 'l_low_rfa.weights' in name:
                l_conv_p.append(p)
            elif name.startswith(('dir_convs', 'dir_scale')):
                l_dir_p.append(p)
            elif name.startswith(('l_lin1', 'l_low_head', 'sa_', 'het_', 'dir_', 'theta_gamma')):
                l_base_p.append(p)
            else:
                spcl_p.append(p)

        if model.semantic_names:
            semantic_ids = {id(p) for head in (model.semantic_g, model.semantic_l) for p in head.parameters()}
            if not semantic_ids.issubset({id(p) for p in spcl_p}):
                raise RuntimeError('Semantic parameters must belong to the SPCL optimizer group')
        if not het_reg and not sa_reg:
            lr_l, wd_l = 0.01, 5e-4
        elif sa_reg:
            lr_l, wd_l = 0.01, 2e-3
        else:
            lr_l, wd_l = 0.005, 5e-4
        if small_hd_het or regularized_het:
            wd_l = 5e-3

        opt = torch.optim.Adam([
            {'params': g_lin_p, 'lr': 0.005, 'weight_decay': 5e-4},
            {'params': g_attn_p, 'lr': 0.005 if model.focused else 0.002,
             'weight_decay': 5e-4 if model.focused else 5e-3},
            {'params': g_spec_p, 'lr': 0.01, 'weight_decay': 5e-4},
            {'params': l_base_p, 'lr': lr_l, 'weight_decay': wd_l},
            {'params': l_dir_p, 'lr': 0.005, 'weight_decay': 5e-3 if (small_hd_het or regularized_het) else 0.0},
            {'params': l_conv_p, 'lr': 0.01, 'weight_decay': 1e-2},
            {'params': spcl_p, 'lr': 0.005, 'weight_decay': 5e-4},
        ])
        conf = torch.ones(n)
        ema_probs = None
        # At the *start* of epoch 20, SPGCF has not yet published its first EMA.
        # The bootstrap uses earlier model predictions only. It never controls
        # confidence, co-training or the original update schedule.
        warmup_probs = None
        use_debias = model.debiased and ablation not in ('no_spcl', 'naive_spcl')
        agree_mask = None
        best_v, best_g, best_l, best_ep = -1.0, 0.0, 0.0, 0
        best_state = None
        best_conf = None
        best_diagnostics = None
        validation_history = []
        train_started = time.perf_counter()

        for ep in range(1, epochs + 1):
            model.train()
            opt.zero_grad()
            out = model(prep, conf)
            ce = (
                F.cross_entropy(out['logits_psgf'][tr], y[tr])
                + F.cross_entropy(out['logits_l'][tr], y[tr])
            )
            if ablation != 'no_spcl':
                pace = pace_start + (pace_end - pace_start) * (ep - 1) / max(1, epochs - 1)
                anc = torch.randperm(n)[:min(256, n)]
                zg, zl = out['z_global'][anc], out['z_local'][anc]
                if use_debias:
                    ema_seen = ema_probs if ema_probs is not None else warmup_probs
                    neg = negative_pair_weights(anc, tr, y, ema_seen, ep)
                    nl = symmetric_infonce(zg, zl, tau=tau, negative_weights=neg)
                else:
                    nl = symmetric_infonce(zg, zl, tau=tau)
                with torch.no_grad():
                    vc = (pace / nl.clamp_min(1e-6)).clamp(0.0, 1.0)
                cl_l = (vc * nl - pace * torch.log(vc + 1e-6)).mean()

                if ablation == 'naive_spcl':
                    # Naive un-paced positive attraction across ALL edges (over-smooths inter-class boundaries & crashes heterophily!)
                    if ei.shape[1] > 0:
                        eidx = torch.randint(0, ei.shape[1], (min(1024, ei.shape[1]),))
                        u, v = ei[0, eidx], ei[1, eidx]
                        pg_e = F.softmax(out['logits_psgf'], dim=1)
                        pl_e = F.softmax(out['logits_l'], dim=1)
                        pdiff = 0.5 * ((pg_e[u] - pg_e[v]).square().sum(dim=1) + (pl_e[u] - pl_e[v]).square().sum(dim=1))
                        loss = ce + 0.05 * nl.mean() + 3.50 * pdiff.mean()
                    else:
                        loss = ce + 0.05 * nl.mean()
                else:
                    # HC-SPCL: Polarity-gated self-paced homophilic smoothness + Dual-View EMA agreement co-training!
                    if ei.shape[1] > 0:
                        eidx = torch.randint(0, ei.shape[1], (min(1024, ei.shape[1]),))
                        u, v = ei[0, eidx], ei[1, eidx]
                        cos_e = (out['z_global'][u] * out['z_local'][v]).sum(dim=1)
                        pol = 0.5 * (out['polarity'][u].detach() + out['polarity'][v].detach())
                        e_err = edge_residual(cos_e, pol) if use_debias else (cos_e - pol).square()
                        with torch.no_grad():
                            if use_debias:
                                ve = edge_weights(e_err, ep, epochs)
                            else:
                                ve = (pace / (e_err + 0.25)).clamp(0.0, 1.0)
                        edge_l = (ve * e_err).mean()
                        pg_e = F.softmax(out['logits_psgf'], dim=1)
                        pl_e = F.softmax(out['logits_l'], dim=1)
                        pdiff = 0.5 * ((pg_e[u] - pg_e[v]).square().sum(dim=1) + (pl_e[u] - pl_e[v]).square().sum(dim=1))
                        pos_edge_sm = (ve * F.relu(pol - pol_th) * pdiff).mean()
                    else:
                        edge_l = cl_l * 0.0
                        pos_edge_sm = cl_l * 0.0

                    if ep >= 30 and ema_probs is not None and bool(unl.any()):
                        with torch.no_grad():
                            ps = ema_probs.pow(2.0)
                            ps = ps / ps.sum(dim=1, keepdim=True).clamp_min(1e-8)
                            cf = ema_probs.max(dim=1).values
                            th = max(0.65, 0.80 - 0.15 * ((pace - 0.5) / 3.5))
                            sp_w = agree_mask * unl.float() * (F.relu(cf - th) / max(1.0 - th, 0.10)).clamp(0.0, 1.0)
                        if float(sp_w.sum().item()) > 1.0:
                            kl_g = -(ps * F.log_softmax(out['logits_psgf'], dim=1)).sum(dim=1)
                            kl_l = -(ps * F.log_softmax(out['logits_l'], dim=1)).sum(dim=1)
                            ramp = min(1.0, (ep - 30) / 50.0)
                            co_loss = ramp * ((sp_w * (kl_g + kl_l)).sum() / sp_w.sum().clamp_min(1.0))
                        else:
                            co_loss = cl_l * 0.0
                    else:
                        co_loss = cl_l * 0.0

                    loss = ce + 0.08 * cl_l + 0.05 * edge_l + w_pos_sm * pos_edge_sm + w_co * co_loss
            else:
                loss = ce

            if het_reg and local_conv == 'dir_gat_sep':
                rng_before = torch.get_rng_state().clone()
                aux_before = model._p2_dropout_state.clone()
            loss.backward()
            if het_reg and local_conv == 'dir_gat_sep':
                if not torch.equal(rng_before, torch.get_rng_state()) or not torch.equal(aux_before, model._p2_dropout_state):
                    raise RuntimeError('Checkpoint RNG mismatch')
            torch.nn.utils.clip_grad_norm_(g_lin_p + g_attn_p + g_spec_p, 5.0)
            torch.nn.utils.clip_grad_norm_(l_base_p + l_dir_p + l_conv_p, 5.0)
            opt.step()

            if ep == 1 or ep % 5 == 0:
                # Teacher updates use only the neutral blend. The calibration
                # result enters validation and a detached checkpoint copy only.
                model.eval()
                with torch.no_grad():
                    eval_conf = conf.detach().clone()
                    ev = model(prep, conf)
                    neutral = rms_blend(ev['logits_g'], ev['logits_l'], 0.5)
                    if use_debias and ep < 20:
                        p_warmup = F.softmax(neutral, dim=1)
                        warmup_probs = p_warmup if warmup_probs is None else 0.75 * warmup_probs + 0.25 * p_warmup
                    if ema_enabled(ablation, ep):
                        p_ev = F.softmax(neutral, dim=1)
                        ema_probs = p_ev.clone() if ema_probs is None else (0.75 * ema_probs + 0.25 * p_ev)
                        agree_mask = (ev['logits_g'].argmax(1) == ev['logits_l'].argmax(1)).float()
                        conf = ema_probs.max(dim=1).values
                    if validation_calibrator is None:
                        raise ValueError('Provide a validation-only NLL calibration callback')
                    w, nll, nll_neutral = validation_calibrator(ev['logits_g'][va], ev['logits_l'][va])
                    if not (0.0 <= w <= 1.0 and math.isfinite(nll) and math.isfinite(nll_neutral)):
                        raise ValueError('Invalid calibration result')
                    calibrated = rms_blend(ev['logits_g'], ev['logits_l'], w)
                    va_acc = float(metric_fn(calibrated, y, va))
                    cal = dict(w_g=w, w_g_cal=w, w_g_train=0.5, nll_cal=nll, nll_neutral=nll_neutral)
                    if va_acc > best_v + 1e-9:
                        best_v = va_acc
                        best_g = float(metric_fn(ev['logits_g'], y, va))
                        best_l = float(metric_fn(ev['logits_l'], y, va))
                        best_ep = ep
                        best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
                        best_state['w_g_cal'].fill_(w)
                        best_conf = eval_conf
                        best_diagnostics = {'w_att': float(ev['w_att']), **cal}
                        if any(model.options.values()):
                            best_diagnostics.update(_candidate_diagnostics(model, ep, epochs))
                            if het_reg and 'ridge_relative_change' in ev:
                                best_diagnostics['ridge_relative_change'] = float(ev['ridge_relative_change'])
                    validation_history.append({'epoch': ep, 'validation': va_acc, 'loss': float(loss.detach()),
                                               'w_att': float(ev['w_att']), **cal})
                if epoch_callback is not None:
                    epoch_callback({'split': int(s), 'epoch': ep, 'best_epoch': best_ep, 'best_validation': best_v,
                                    'validation': va_acc, 'elapsed_s': time.perf_counter() - train_started})
                if ep >= 160 and (ep - best_ep) >= patience:
                    break
        training_s = time.perf_counter() - train_started
        if best_state is None:
            raise RuntimeError('No finite validation-selected checkpoint was produced')
        model.load_state_dict(best_state)
        model.eval()
        record = {'split': int(s), 'seed': int(seed), 'best_epoch': best_ep, 'val_score': best_v,
                  'validation_global': best_g, 'validation_local': best_l, 'epochs_run': ep,
                  'training_s': training_s, 'epoch_ms': 1000.0 * training_s / ep,
                  'parameters': sum(p.numel() for p in model.parameters()),
                  'model_mb': sum(t.numel() * t.element_size() for t in model.state_dict().values()) / 1e6,
                  'small_hd_het': small_hd_het, 'het_regime': het_reg, 'sample_abundant': sa_reg,
                  'attention_gate_in_optimizer': any(p is getattr(model, 'theta_att_gate', None) for g in opt.param_groups for p in g['params']),
                  'optimizer_groups': [{'lr': g['lr'], 'weight_decay': g['weight_decay'],
                                        'parameter_tensors': len(g['params'])} for g in opt.param_groups],
                  'best_diagnostics': best_diagnostics, 'validation_history': validation_history,
                  'graph_protocol': dict(het_regime=het_reg, sample_abundant=sa_reg, small_hd_het=small_hd_het, p_in_g=inherited_dropout),
                  'effective_p_in_g': 0.50 if (small_hd_het or regularized_het) else inherited_dropout,
                  'config': {'local_conv': local_conv, 'dir_alpha': dir_alpha, 'dir_hidden': dir_hidden,
                             'reg_tier': reg_tier, 'relation_fusion': relation_fusion, 'K': K, 'hidden': 64, 'epochs': epochs, 'patience': patience,
                             'basis': basis, 'gamma_init': gamma_init, 'beta_init': beta_init,
                             'tau': tau, 'pace_start': pace_start, 'pace_end': pace_end, 'seed_base': seed_base}}
        if any(model.options.values()):
            record['options'] = model.options.copy()
            record['config']['dir_hidden'] = model.dir_hidden
        if split_callback is not None:
            split_callback(record, model, best_conf)
        vals.append(best_v); gs.append(best_g); ls.append(best_l)
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0), vals, statistics.mean(gs), statistics.mean(ls)

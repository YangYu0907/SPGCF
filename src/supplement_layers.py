"""Interventions used only in the filtering and directed-depth experiments."""
import sys
import torch
from torch import nn
from torch.nn import functional as F

import spgcf as release
from spgcf import drop_linear, rms_blend, spmm


class FilterStudy(release.SPGCF):
    """Independently vary attention presmoothing and output propagation.

    This is the low-sample homophilic branch only. All weights and initialization
    come from SPGCF. The optional gate is included in the spectral optimizer group
    by the existing theta_g_post prefix rule.
    """
    def __init__(self, *args, presmooth=True, gate_init=None, **kwargs):
        super().__init__(*args, **kwargs)
        if (self.protocol[:2] != (False, False) or self.relation_names
                or self.ablation not in ('full', 'no_psgf')):
            raise ValueError('Unexpected model configuration for the filter study')
        self.presmooth = presmooth
        if gate_init is not None:
            if self.ablation != 'full':
                raise ValueError('The learned gate requires output propagation')
            with torch.random.fork_rng(devices=[]):
                self.theta_g_post_r1 = nn.Parameter(torch.tensor(float(gate_init)))

    def _forward_view(self, prep, confidence=None):
        x = prep['x']
        xp = prep['x_pack']
        if confidence is None:
            confidence = x.new_ones(prep['n'])
        ls_in = torch.cat([prep['moments'], confidence.unsqueeze(1)], dim=1)
        phi = self.localsim_mlp(ls_in).squeeze(1)
        polarity = torch.tanh(4.5 * prep['moments'][:, 1] + 0.30 * torch.tanh(phi))
        weights, _ = self.series_weights()
        sym_sl = prep['ops']['sym_sl']
        p_in_g = self.protocol[3]

        h_g0 = F.relu(drop_linear(xp, self.g_lin1, p_in_g, self.training))
        h_a0 = F.relu(drop_linear(xp, self.g_att_in, p_in_g, self.training))
        tokens = spmm(sym_sl, spmm(sym_sl, h_a0)) if self.presmooth else h_a0
        att_in = F.dropout(tokens, 0.40, self.training)
        h_att = F.relu(self.global_attention(att_in))
        w_att = 0.25 * torch.sigmoid(self.theta_att_gate)
        h_glob = h_g0 + w_att * h_att
        raw = self.g_psgf_head(F.dropout(h_glob, self.dp, self.training))
        logits_g = raw
        if self.ablation != 'no_psgf':
            logits_g = self._db_psgf_propagate(
                F.dropout(raw, self.dprate, self.training), prep, weights[0])
            if hasattr(self, 'theta_g_post_r1'):
                a = torch.sigmoid(self.theta_g_post_r1)
                logits_g = (1.0 - a) * raw + a * logits_g

        h0_l = F.relu(drop_linear(xp, self.l_lin1, self.dp, self.training))
        h_low = self.l_low_rfa(h0_l, sym_sl, self.dp, self.training, use_rfa=True)
        logits_l = self.l_low_head(F.dropout(h_low, self.dp, self.training))
        w_g = 0.38 + 0.28 * torch.sigmoid(self.theta_view_g)
        logits = rms_blend(logits_g, logits_l, w_g)
        zg = F.normalize(self.proj_global(h_glob), dim=1)
        zl = F.normalize(self.proj_local(h_low), dim=1)
        return dict(logits=logits, logits_g=logits_g, logits_psgf=logits_g,
                    logits_l=logits_l, z_global=zg, z_local=zl, polarity=polarity,
                    w_g=w_g, w_att=w_att, attention_input=att_in, relation_weights=None,
                    embedding=None if self.training else torch.cat([
                        F.normalize(h_glob, dim=1), F.normalize(h_low, dim=1)], dim=1))


class DirectedDepth(release.SPGCF):
    """Set m_hops = K before constructing any layer, preserving all RNG draws."""
    def __setattr__(self, name, value):
        super().__setattr__(name, self.K if name == 'm_hops' else value)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        k = self.K
        if (self.m_hops != k or len(self.dir_convs) != k or
                self.local_conv != 'dir_gcn' or self.dir_alpha != 1.0):
            raise RuntimeError('Incorrect directed chain')
        visits = []
        self.counts = dict(train_passes=0, eval_passes=0, depth=k)
        for index, layer in enumerate(self.dir_convs):
            layer.register_forward_hook(lambda mod, args, out, i=index: visits.append(i))

        def verify(module, args, outputs):
            if visits != list(range(k)):
                raise RuntimeError('The directed layers did not run in the expected order')
            visits.clear()
            self.counts['train_passes' if module.training else 'eval_passes'] += 1

        self.register_forward_hook(verify)

    @torch.no_grad()
    def restored_views(self, prep, confidence):
        """Observe hd before JK pooling without changing the forward program."""
        terminal = []
        target = self._forward_view.__code__

        def observe(frame, event, value):
            if event == 'return' and frame.f_code is target and value is not None:
                terminal.append(frame.f_locals['hd'].detach())

        previous = sys.getprofile()
        try:
            sys.setprofile(observe)
            outputs = self(prep, confidence)
        finally:
            sys.setprofile(previous)
        if len(terminal) != 1:
            raise RuntimeError('Expected one final directed representation')
        return outputs, terminal[0]

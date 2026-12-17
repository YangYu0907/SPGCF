"""Sparse operators, feature dropout and the global and local layers."""
import math

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
import torch.nn.functional as F


class FastCSRMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, op, op_t, dense):
        ctx.op_t = op_t
        return torch.sparse.mm(op, dense)

    @staticmethod
    def backward(ctx, grad):
        return None, None, torch.sparse.mm(ctx.op_t, grad)


class FastSparseDropLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, crow, col, crow_t, col_t, perm_t, vals, shape, weight, bias, p, training):
        v_drop = F.dropout(vals, p, True) if (training and p > 0.0) else vals
        csr = torch.sparse_csr_tensor(crow, col, v_drop, shape)
        out = torch.sparse.mm(csr, weight.T)
        if bias is not None:
            out = out + bias
        ctx.save_for_backward(crow_t, col_t, perm_t, v_drop)
        ctx.shape_t = (shape[1], shape[0])
        ctx.has_bias = bias is not None
        return out

    @staticmethod
    def backward(ctx, grad_out):
        crow_t, col_t, perm_t, v_drop = ctx.saved_tensors
        csr_t = torch.sparse_csr_tensor(crow_t, col_t, v_drop[perm_t], ctx.shape_t)
        grad_w = torch.sparse.mm(csr_t, grad_out).T
        grad_b = grad_out.sum(dim=0) if ctx.has_bias else None
        return None, None, None, None, None, None, None, grad_w, grad_b, None, None


def build_sparse_x(x_dense):
    n, d = x_dense.shape
    nnz = int((x_dense != 0).sum().item())
    if nnz / max(n * d, 1) < 0.25 and nnz > 0:
        csr = sp.csr_matrix(x_dense.numpy().astype(np.float32))
        csr.sort_indices()
        idx_mat = sp.csr_matrix((np.arange(csr.nnz, dtype=np.int64), csr.indices, csr.indptr), shape=(n, d))
        csc = idx_mat.T.tocsr()
        csc.sort_indices()
        return {
            'is_sparse': True,
            'crow': torch.from_numpy(csr.indptr.astype(np.int32)),
            'col': torch.from_numpy(csr.indices.astype(np.int32)),
            'vals': torch.from_numpy(csr.data.astype(np.float32)),
            'crow_t': torch.from_numpy(csc.indptr.astype(np.int32)),
            'col_t': torch.from_numpy(csc.indices.astype(np.int32)),
            'perm_t': torch.from_numpy(csc.data.astype(np.int64)),
            'shape': (n, d),
        }
    return {'is_sparse': False, 'dense': x_dense}


def drop_linear(x_pack, lin, p, training):
    if x_pack['is_sparse']:
        return FastSparseDropLinear.apply(
            x_pack['crow'], x_pack['col'], x_pack['crow_t'], x_pack['col_t'],
            x_pack['perm_t'], x_pack['vals'], x_pack['shape'],
            lin.weight, lin.bias, p, training
        )
    xd = F.dropout(x_pack['dense'], p, training) if (training and p > 0.0) else x_pack['dense']
    return lin(xd)


def csr_pair(mat):
    m = mat.tocsr().astype(np.float32)
    m.sort_indices()
    mt = m.T.tocsr().astype(np.float32)
    mt.sort_indices()
    def make(c):
        return torch.sparse_csr_tensor(
            torch.from_numpy(c.indptr.astype(np.int32)),
            torch.from_numpy(c.indices.astype(np.int32)),
            torch.from_numpy(c.data),
            c.shape,
        )
    return make(m), make(mt)


def spmm(pair, x):
    if torch.is_grad_enabled() and x.requires_grad:
        return FastCSRMM.apply(pair[0], pair[1], x)
    return torch.sparse.mm(pair[0], x)


def row_norm(h):
    s = h.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
    return F.normalize(h / s, p=2, dim=-1, eps=1e-12)


class LinearGlobalAttention(nn.Module):
    """Exact q/k/v/out/norm signature matching StreamedQuadraticAttention."""
    def __init__(self, d):
        super().__init__()
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, h):
        q = F.elu(self.q(h)) + 1.0
        k = F.elu(self.k(h)) + 1.0
        v = self.v(h)
        kv = k.T @ v
        den = (q @ k.sum(0)).unsqueeze(1).clamp_min(1e-6)
        return self.norm(h + self.out((q @ kv) / den))


class LowPassRFA(nn.Module):
    """Exact K-layer Residual Feedback Aggregation (initial residual + decaying identity map)."""
    def __init__(self, hidden=64, layers=10, alpha=0.1, theta=0.5):
        super().__init__()
        self.layers = layers
        self.alpha = alpha
        self.theta = theta
        self.weights = nn.ParameterList([nn.Parameter(torch.empty(hidden, hidden)) for _ in range(layers)])
        for w in self.weights:
            bound = 1.0 / math.sqrt(hidden)
            nn.init.uniform_(w, -bound, bound)

    def forward(self, x0, sym_sl, dp, training, use_rfa=True):
        x = x0
        for ell in range(self.layers):
            h_in = F.dropout(x, dp, training)
            prop = spmm(sym_sl, h_in)
            if use_rfa:
                sup = (1.0 - self.alpha) * prop + self.alpha * x0
                beta_l = math.log(self.theta / (ell + 1.0) + 1.0)
                x = F.relu((1.0 - beta_l) * sup + beta_l * (sup @ self.weights[ell]))
            else:
                # True no-RFA ablation: plain un-damped graph conv -> genuine over-smoothing!
                x = F.relu(prop @ self.weights[ell])
        return x


class CoupledDirRFAConv(nn.Module):
    def __init__(self, in_d, out_d):
        super().__init__()
        self.lin_out = nn.Linear(in_d, out_d)
        self.lin_in = nn.Linear(in_d, out_d)
        self.theta_dir = nn.Parameter(torch.tensor(0.5))

    def forward(self, h, out_op, in_op, directed=True):
        if directed:
            a = torch.sigmoid(self.theta_dir)
            return a * self.lin_out(spmm(out_op, h)) + (1.0 - a) * self.lin_in(spmm(in_op, h))
        hs = spmm(out_op, h)
        return 0.5 * (self.lin_out(hs) + self.lin_in(hs))

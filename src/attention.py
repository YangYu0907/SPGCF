"""Direct softmax attention in bounded query blocks and controlled edge additions."""
import hashlib
import math
import numpy as np
import torch
from torch import nn
from torch.autograd import Function


class _StreamedSoftmax(Function):
    @staticmethod
    def forward(ctx, query, key, value, query_chunk):
        n = query.shape[0]
        if n < 2:
            raise ValueError('The streamed graph-attention comparison requires N >= 2.')
        chunk = min(int(query_chunk), 256, n - 1)
        scale = query.shape[1] ** -0.5
        output = torch.empty((n, value.shape[1]), dtype=query.dtype, device=query.device)
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            probability = torch.softmax((query[start:stop] @ key.T) * scale, dim=1)
            output[start:stop] = probability @ value
        ctx.save_for_backward(query, key, value)
        ctx.chunk = chunk
        ctx.scale = scale
        return output

    @staticmethod
    def backward(ctx, grad_output):
        query, key, value = ctx.saved_tensors
        dq = torch.zeros_like(query)
        dk = torch.zeros_like(key)
        dv = torch.zeros_like(value)
        for start in range(0, len(query), ctx.chunk):
            stop = min(start + ctx.chunk, len(query))
            q = query[start:stop]
            g = grad_output[start:stop]
            probability = torch.softmax((q @ key.T) * ctx.scale, dim=1)
            dp = g @ value.T
            ds = probability * (dp - (dp * probability).sum(dim=1, keepdim=True))
            dq[start:stop] = (ds @ key) * ctx.scale
            dk.add_((ds.T @ q) * ctx.scale)
            dv.add_(probability.T @ g)
        return dq, dk, dv, None


class StreamedQuadraticAttention(nn.Module):
    """Single-head exact softmax attention, O(N^2 d) time, O(256 N + Nd) space.

    Projection/output/residual shapes match LinearGlobalAttention. No dropout is
    inserted here, so the comparison changes only the attention kernel.
    """
    def __init__(self, width, query_chunk=256):
        super().__init__()
        if not 1 <= query_chunk <= 256:
            raise ValueError('query_chunk must be in [1, 256]')
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.query_chunk = query_chunk
        self.last_raw_query = None
        self.last_raw_key = None

    def forward(self, h):
        q, k, v = self.q(h), self.k(h), self.v(h)
        result = _StreamedSoftmax.apply(q, k, v, self.query_chunk)
        if not self.training:
            self.last_raw_query = q.detach()
            self.last_raw_key = k.detach()
        return self.norm(h + self.out(result))


def inject_random_edges(data, fraction=0.10, seed=20261211):
    """Add previously absent links without reading labels or constructing N x N.

    Directed graphs use arcs as units. Undirected graphs use unordered pairs and
    add both orientations. The returned Boolean mask indexes the exact appended
    edge list used by EdgeCurriculum. Existing cross-class edges are never called
    corruption. Ground truth here means the known injection intervention only.
    """
    if not 0 < fraction < 1:
        raise ValueError('corruption fraction must be between zero and one')
    original = data['edge_index'].detach().cpu().numpy().astype(np.int64, copy=False)
    n = data['x'].shape[0]
    directed = bool(data['metadata']['directed'])
    if directed:
        existing = {int(a) * n + int(b) for a, b in original.T if a != b}
        capacity = n * (n - 1)
    else:
        existing = {min(int(a), int(b)) * n + max(int(a), int(b)) for a, b in original.T if a != b}
        capacity = n * (n - 1) // 2
    count = int(math.ceil(len(existing) * fraction))
    if count > capacity - len(existing):
        raise ValueError('Graph has insufficient non-edges for the requested injection')
    rng = np.random.default_rng(seed)
    added = set()
    while len(added) < count:
        sample_count = min(max(1024, 2 * (count - len(added))), 20000)
        source = rng.integers(0, n, size=sample_count)
        target = rng.integers(0, n, size=sample_count)
        for aa, bb in zip(source, target):
            a, b = int(aa), int(bb)
            if a == b:
                continue
            code = a * n + b if directed else min(a, b) * n + max(a, b)
            if code not in existing:
                added.add(code)
            if len(added) == count:
                break
    arcs = [(code // n, code % n) for code in sorted(added)]
    if not directed:
        arcs = [edge for a, b in arcs for edge in ((a, b), (b, a))]
    injected = np.asarray(arcs, dtype=np.int64).T
    edge_index = np.concatenate([original, injected], axis=1)
    truth = np.zeros(edge_index.shape[1], dtype=bool)
    truth[original.shape[1]:] = True
    graph_hash = hashlib.sha256(edge_index.tobytes(order='C')).hexdigest()
    modified = dict(data)
    modified['name'] = f"{data['name']}__noise{seed}_{graph_hash[:10]}"
    modified['edge_index'] = torch.from_numpy(edge_index)
    modified['metadata'] = dict(data['metadata'])
    modified['metadata']['analysis_original_n_edges_stored'] = modified['metadata'].get('n_edges_stored')
    modified['metadata']['n_edges_stored'] = int(edge_index.shape[1])
    if 'edge_homophily' in modified['metadata']:
        modified['metadata']['analysis_original_edge_homophily'] = modified['metadata'].pop('edge_homophily')
    # Label-derived metadata for the original graph is not silently relabeled
    # as a statistic of the injected graph; noise generation never reads y.
    modified['metadata'].pop('input_sha256', None)
    intervention = {
        'kind': 'label-independent random addition of previously absent observed-graph links',
        'seed': int(seed), 'requested_fraction_of_original_edge_units': fraction,
        'edge_unit': 'directed arc' if directed else 'unordered pair',
        'n_original_units': len(existing), 'n_injected_units': count,
        'n_original_stored_arcs': int(original.shape[1]), 'n_injected_stored_arcs': len(arcs),
        'n_total_stored_arcs': int(edge_index.shape[1]),
        'injected_fraction_of_resulting_stored_arcs': float(truth.mean()),
        'edge_sha256': graph_hash, 'labels_used_to_generate_noise': False,
        'interpretation': 'Detection of injected links; original heterophilic edges remain non-corrupted ground truth.',
    }
    modified['metadata'].update(analysis_original_dataset=data['name'], corruption=intervention)
    return modified, truth, intervention


def corruption_metrics(weights, injected_mask, attenuation_threshold=0.999):
    from sklearn.metrics import average_precision_score, roc_auc_score
    weights = np.asarray(weights).reshape(-1)
    truth = np.asarray(injected_mask, dtype=bool).reshape(-1)
    if len(weights) != len(truth):
        raise ValueError('Corruption mask and saved edge-confidence vectors are not aligned')
    selected = weights < attenuation_threshold
    tp = int(np.count_nonzero(selected & truth))
    fp = int(np.count_nonzero(selected & ~truth))
    fn = int(np.count_nonzero(~selected & truth))
    tn = int(np.count_nonzero(~selected & ~truth))
    return {
        'attenuation_threshold': attenuation_threshold,
        'definition': 'Positive = injected link; selected = final validation-selected edge confidence below threshold. No edges are physically removed.',
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
        'attenuated_edge_precision': tp / (tp + fp) if tp + fp else None,
        'injected_edge_recall': tp / (tp + fn) if tp + fn else None,
        'original_edge_false_positive_rate': fp / (fp + tn) if fp + tn else None,
        'injected_prior': float(truth.mean()),
        'confidence_detection_roc_auc': float(roc_auc_score(truth, 1 - weights)),
        'confidence_detection_average_precision': float(average_precision_score(truth, 1 - weights)),
        'mean_confidence_injected': float(weights[truth].mean()),
        'mean_confidence_original': float(weights[~truth].mean()),
    }

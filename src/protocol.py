"""Fold-specific labels and sparse operators. Test labels are returned separately."""
from pathlib import Path
import gc
import hashlib

PROJECT = ROOT = Path(__file__).resolve().parents[1]


def _dependencies():
    import numpy as np
    import scipy.sparse as sp
    import torch
    import layers
    import data_protocol
    return np, sp, torch, layers, data_protocol


def _operator_matrices(edge_index, n, np, sp):
    """Same raw-direction and symmetric operators as selected graph loader."""
    ei_np = edge_index.numpy()
    a_raw = sp.csr_matrix((np.ones(ei_np.shape[1], np.float32), (ei_np[0], ei_np[1])), shape=(n, n))
    a_raw.data[:] = 1.0
    a_raw.eliminate_zeros()
    a_raw.sort_indices()
    a = a_raw.copy()
    a.setdiag(0)
    a.eliminate_zeros()
    directed = bool((a != a.T).nnz > 0)
    u = a.maximum(a.T).tocsr()
    u.setdiag(0)
    u.eliminate_zeros()
    deg_u = np.asarray(u.sum(1)).ravel()
    sym_nl = (sp.diags(np.maximum(deg_u, 1.0) ** -0.5) @ u @ sp.diags(np.maximum(deg_u, 1.0) ** -0.5)).tocsr()
    u_sl = (u + sp.eye(n, format='csr', dtype=np.float32)).tocsr()
    deg_sl = np.asarray(u_sl.sum(1)).ravel()
    sym_sl = (sp.diags(np.maximum(deg_sl, 1.0) ** -0.5) @ u_sl @ sp.diags(np.maximum(deg_sl, 1.0) ** -0.5)).tocsr()
    high_op = (0.5 * (sp.eye(n, format='csr', dtype=np.float32) - sym_nl)).tocsr()
    dr_raw = np.asarray(a_raw.sum(1)).ravel()
    dc_raw = np.asarray(a_raw.sum(0)).ravel()
    do_inv = sp.diags(np.where(dr_raw > 0, np.maximum(dr_raw, 1e-12) ** -0.5, 0.0))
    di_inv = sp.diags(np.where(dc_raw > 0, np.maximum(dc_raw, 1e-12) ** -0.5, 0.0))
    out_op = (do_inv @ a_raw @ di_inv).tocsr()
    in_op = out_op.T.tocsr()
    ops = {'sym_nl': sym_nl, 'neg_sym_nl': -sym_nl, 'sym_sl': sym_sl,
           'high': high_op, 'out': out_op, 'in': in_op}
    return ops, a, u, deg_u, directed


def _topology_prep(x, edge_index, np, sp, torch, unified):
    n, d = x.shape
    matrices, a, u, deg_u, directed = _operator_matrices(edge_index, n, np, sp)
    dr = np.asarray(a.sum(1)).ravel()
    dc = np.asarray(a.sum(0)).ravel()
    coo_u = u.tocoo()
    ru = torch.from_numpy(coo_u.row.astype(np.int64))
    cu = torch.from_numpy(coo_u.col.astype(np.int64))
    cos_vals = [(x[s] * x[t]).sum(dim=1) for s, t in zip(ru.split(32768), cu.split(32768))]
    cos_all = torch.cat(cos_vals, dim=0) if cos_vals else x.new_zeros(0)
    mu_rand = float((x.mean(0).norm() ** 2).item())
    deg_t = torch.from_numpy(deg_u.astype(np.float32))
    deg_c = deg_t.clamp_min(1.0)
    mean_cos = x.new_zeros(n)
    sq_cos = x.new_zeros(n)
    if len(ru):
        mean_cos.index_add_(0, ru, cos_all)
        mean_cos.div_(deg_c)
        sq_cos.index_add_(0, ru, (cos_all - mean_cos[ru]).square())
        sq_cos.div_(deg_c)
    std_cos = sq_cos.clamp_min(0.0).sqrt()
    log_out = torch.from_numpy(np.log1p(dr).astype(np.float32))
    log_in = torch.from_numpy(np.log1p(dc).astype(np.float32))
    log_u = torch.from_numpy(np.log1p(deg_u).astype(np.float32))
    has_nb = (deg_t > 0).float()
    moments = torch.stack([
        mean_cos, mean_cos - mu_rand, std_cos, has_nb,
        log_u / max(float(log_u.max()), 1.0),
        log_out / max(float(log_out.max()), 1.0),
        log_in / max(float(log_in.max()), 1.0),
        (log_out - log_in) / max(float(max(log_out.max(), log_in.max())), 1.0),
    ], dim=1)
    coo_a = a.tocoo()
    edge_ns = torch.from_numpy(np.vstack([coo_a.row, coo_a.col]).astype(np.int64))
    return {'x': x, 'x_pack': unified.build_sparse_x(x), 'n': n, 'd': d,
            'directed': directed, 'moments': moments, 'edge_index_ns': edge_ns,
            'ops': {name: unified.csr_pair(mat) for name, mat in matrices.items()}}


def load_golden_fix_prep(name, K=10, physics_dim=256, label_access='train_val', split=0):
    """Load one fold. Other folds retain masks but carry all--1 label arrays.

    Final test labels are obtained separately by load_test_labels, after model
    selection. No formal result or existing cache bytes are overwritten here.
    """
    if label_access != 'train_val':
        raise ValueError('This training prep exposes selected train/val labels only')
    np, sp, torch, unified, protocol = _dependencies()
    if name not in protocol.DATASETS:
        raise ValueError('Unknown registered dataset: ' + name)
    path = ROOT / 'data/processed' / (name + '.pt')
    bundle = torch.load(path, weights_only=True, mmap=True)
    formal_masks, split_protocol = protocol._fixed_masks(name, bundle, 'train_val')
    if not 0 <= split < len(formal_masks):
        raise IndexError('Split outside formal protocol')
    raw_y = bundle['y'].long().reshape(-1)
    selected = formal_masks[split]
    visible = selected['train'] | selected['val']
    for fold in formal_masks:
        if any(bool((fold[a] & fold[b]).any()) for a, b in [('train','val'),('train','test'),('val','test')]):
            raise ValueError('Overlapping formal masks')
        if not all(bool(m.any()) for m in fold.values()):
            raise ValueError('Empty formal mask')
    classes = torch.unique(raw_y[selected['train']]).sort().values
    if len(classes) == 0 or bool((classes < 0).any()):
        raise ValueError('Training labels must be known; no test-label fallback')
    num_classes = int(classes.max()) + 1
    masks = []
    for fold_index, fold in enumerate(formal_masks):
        split_y = torch.full_like(raw_y, -1)
        if fold_index == split:
            split_y[visible] = raw_y[visible]
        masks.append((fold['train'], fold['val'], split_y))
    owners = []
    try:
        x, feature_protocol, feature_cache = protocol._features(name, bundle['x'], physics_dim, owners)
        edge_index = bundle['edge_index'].long().clone()
        relations = {key: value.long().clone() for key, value in bundle.get('relations', {}).items()}
        n_features_original = int(bundle['x'].shape[1])
        del raw_y, bundle
        gc.collect()
        prep = _topology_prep(x, edge_index, np, sp, torch, unified)
        relation_ops = {}
        for key in sorted(relations):
            relation_matrices = _operator_matrices(relations[key], len(x), np, sp)[0]
            relation_ops[key] = {op: unified.csr_pair(mat) for op, mat in relation_matrices.items()}
        metadata = {
            'protocol_version': 'split_adapter', 'dataset': name,
            'selected_split': split, 'label_access': 'selected_split_train_val',
            'source_bundle': str(path), 'source_size_bytes': path.stat().st_size,
            'source_mtime_ns': path.stat().st_mtime_ns,
            'feature_protocol': feature_protocol, 'feature_cache': feature_cache,
            'n_features_original': n_features_original, 'n_features_used': int(x.shape[1]),
            'split_protocol': split_protocol, 'split_sha256': protocol.mask_digest(formal_masks),
            'split_sizes': [{key:int(value.sum()) for key,value in fold.items()} for fold in formal_masks],
            'n_nodes': int(x.shape[0]), 'n_classes': num_classes,
            'class_count_source': 'training labels of selected split',
            'relations': {key:int(relations[key].shape[1]) for key in sorted(relations)},
            'relation_note': 'Existing prepared relation edges are reused, including DBLP APTPA top-25 truncation.',
            'operator_source': 'selected graph loader; raw self-edges retained only in directed out/in',
            'reference_sources': {'layers.py': hashlib.sha256(Path(unified.__file__).read_bytes()).hexdigest()},
            'metric': 'roc_auc' if name == 'minesweeper' else 'accuracy',
        }
        prep.update(name=name, K=int(K), masks=masks, formal_masks=formal_masks,
                    num_classes=num_classes, metric=metadata['metric'], metadata=metadata,
                    relation_ops=relation_ops, relation_names=list(relation_ops), _feature_maps=owners)
        return prep
    except BaseException:
        from cache_io import close_owners
        close_owners(owners)
        raise


def load_test_labels(prep, split=None):
    """Return (full-length test_mask, test-node labels) only at final evaluation."""
    import torch
    split = prep['metadata']['selected_split'] if split is None else int(split)
    if split != prep['metadata']['selected_split']:
        raise ValueError('Test fold must match the selected training fold')
    path = Path(prep['metadata']['source_bundle'])
    if path.stat().st_size != prep['metadata']['source_size_bytes'] or path.stat().st_mtime_ns != prep['metadata']['source_mtime_ns']:
        raise RuntimeError('Source dataset changed after training prep')
    bundle = torch.load(path, weights_only=True, mmap=True)
    test_mask = prep['formal_masks'][split]['test'].clone()
    test_y = bundle['y'].long().reshape(-1)[test_mask].clone()
    del bundle
    if bool((test_y < 0).any()):
        raise ValueError('Final test mask contains unknown labels')
    return test_mask, test_y


def classification_metric(logits, labels, metric='accuracy'):
    """Return accuracy or positive-class ROC-AUC on the supplied labelled rows, in percent."""
    if metric == 'accuracy':
        return float((logits.argmax(dim=1) == labels).float().mean().item()) * 100.0
    if metric == 'roc_auc':
        from sklearn.metrics import roc_auc_score
        scores = logits.softmax(dim=1)[:, 1].detach().cpu().numpy()
        return float(roc_auc_score(labels.detach().cpu().numpy(), scores)) * 100.0
    raise ValueError('Unsupported registered metric: ' + str(metric))


def release_golden_fix_prep(prep):
    """Drop all views before closing read-only feature mappings."""
    if prep is None:
        return
    from cache_io import close_owners
    owners = prep.pop('_feature_maps', [])
    prep.clear()
    gc.collect()
    close_owners(owners)

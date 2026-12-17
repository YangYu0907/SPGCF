"""SPGCF analysis-only kernels, intervention construction and diagnostics.

The same streamed softmax kernel and random non-edge generator as the original
plan are reused. The selected model, optimizer and loss remain owned by SPGCF.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F

import protocol as protocol
import spgcf as release

_threads = torch.get_num_threads()
try:
    from attention import StreamedQuadraticAttention, inject_random_edges, corruption_metrics
finally:
    torch.set_num_threads(_threads)


def quadratic_factory(query_chunk):
    """Replace only the attention kernel. Keep SPGCF's initial q/k copy and out scale."""
    def factory(*args, **kwargs):
        model = release.SPGCF(*args, **kwargs)
        original = model.global_attention
        with torch.random.fork_rng(devices=[]):
            quadratic = StreamedQuadraticAttention(model.d, query_chunk=query_chunk)
        quadratic.load_state_dict(original.state_dict(), strict=True)
        model.global_attention = quadratic
        return model
    return factory


def inject(prep, spec):
    """Load only the original stored edge list for interventions, never labels."""
    raw = torch.load(prep['metadata']['source_bundle'], weights_only=True, mmap=True)['edge_index'].long().clone()
    return injected_topology(prep, spec, raw)


def injected_topology(prep, spec, raw):
    np_, sp, _, golden, _ = protocol._dependencies()
    inp = {'name':prep['name'], 'x':prep['x'], 'edge_index':raw,
           'metadata':{'directed':prep['directed'], 'n_edges_stored':raw.shape[1]}}
    changed, mask, detail = inject_random_edges(inp, spec['fraction_of_original_edges'], spec['injection_seed'])
    stored = changed['edge_index']
    # Preserve the original self-loops in directed normalization. The loss
    # consumes sorted, coalesced, loop-free arcs, so align the injection truth
    # by endpoint identity rather than assuming the appended order survives.
    prep.update(protocol._topology_prep(prep['x'], stored, np_, sp, torch, golden))
    u, v = prep['edge_index_ns'].numpy()
    code = stored[0].numpy() * prep['n'] + stored[1].numpy()
    truth = np.isin(u*prep['n'] + v, code[mask])
    if int(truth.sum()) != int(mask.sum()):
        raise RuntimeError('Lost injected arcs during topology reconstruction')
    if not np.array_equal(np.sort((u*prep['n']+v)[truth]), np.sort(code[mask])):
        raise RuntimeError('Injected-edge identity error')
    detail.update(n_loss_arcs=len(u), n_injected_loss_arcs=int(truth.sum()),
                  alignment='ordered pairs in reconstructed edge_index_ns')
    return truth, detail, stored.numpy(), mask


def extra_metrics(embedding, edge_index):
    """E is the unique undirected union without loops, nodes are never dropped.

    Zero vectors remain zero after row normalization. Their dot product is
    zero, so MAD contributes 1 on those edges, whereas the squared-distance
    metric contributes 0 or 0.5. Empty edge means and 0/0 ratios are None.
    """
    h = np.asarray(embedding, dtype=np.float64)
    ei = np.asarray(edge_index)
    if h.ndim != 2 or min(h.shape) == 0 or not np.isfinite(h).all():
        raise ValueError('Expected finite, nonempty N x d embedding')
    n, d = h.shape
    if ei.ndim != 2 or ei.shape[0] != 2 or ei.dtype.kind not in 'iu':
        raise ValueError('Expected integral edge index of shape 2 x E')
    if ei.size and (ei.min() < 0 or ei.max() >= n):
        raise ValueError('Invalid node index')
    x, y = ei.astype(np.int64, copy=False)
    take = x != y
    pairs = np.unique(np.minimum(x, y)[take] * n + np.maximum(x, y)[take])
    src, dst = np.divmod(pairs, n)
    lengths = np.sqrt(np.einsum('ij,ij->i', h, h))
    zero = lengths == 0
    unit = h / np.where(zero, 1.0, lengths)[:, None]

    def deviation(z):
        den = np.einsum('ij,ij->', z, z)
        if den == 0:
            return None
        c = z - z.mean(axis=0, keepdims=True, dtype=np.float64)
        return float(np.sqrt(np.einsum('ij,ij->', c, c) / den))

    mad_sum = rw_sum = 0.0
    chunk = max(1, min(8192, 524288 // d))
    for i in range(0, pairs.size, chunk):
        sl = slice(i, i + chunk)
        left, right = unit[src[sl]], unit[dst[sl]]
        cos = np.einsum('ij,ij->i', left, right)
        mad_sum += float(np.sum(1.0 - np.clip(cos, -1.0, 1.0), dtype=np.float64))
        diff = left - right
        rw_sum += float(0.5 * np.einsum('ij,ij->', diff, diff))
    return dict(normalized_deviation=deviation(h),
                rownorm_normalized_deviation=deviation(unit),
                mad_edge=mad_sum / pairs.size if pairs.size else None,
                rw_normalized_energy=rw_sum / pairs.size if pairs.size else None,
                zero_norm_rows=int(zero.sum()))


@torch.no_grad()
def energy(embedding, sym_nl, edge_index=None):
    """Use the SPGCF embedding itself, no extra rescaling. Accumulate in FP64."""
    h = embedding.detach().double()
    n, width = h.shape
    d = h - torch.sparse.mm(sym_nl[0].double(), h)
    fro2 = float(h.square().sum())
    e = float((h*d).sum())/n
    if e < -2e-6 or not math.isfinite(e):
        raise ValueError(f'Invalid Dirichlet energy {e}')
    # Operators are stored as float32. Retain tiny signed raw quadratic forms.
    original = dict(embedding_width=width, embedding_squared_frobenius=fro2,
                dirichlet_embedding=e, dirichlet_energy=e,
                log10_energy=math.log10(e) if e>0 else None,
                dirichlet_energy_per_feature=e/width,
                energy_per_squared_frobenius=e/fro2 if fro2>0 else None,
                dirichlet_rayleigh=e*n/fro2 if fro2>0 else None,
                dirichlet_definition='tr(H.T @ (I - sym_nl) @ H) / N; loop-free symmetric normalization, float64 accumulation',
                log10_definition='log10 of each positive raw energy. Nonpositive values have no real finite log.')
    if edge_index is None:
        edge_index = sym_nl[0].to_sparse_coo().coalesce().indices()
    original.update(extra_metrics(h.cpu().numpy(), edge_index.detach().cpu().numpy()))
    return original


@torch.no_grad()
def corrupt_diagnostics(task, prep, outputs, record, intervention, artifacts):
    truth, detail, raw, original_mask = intervention
    c = task['config']
    step = record['best_epoch']
    pace = c['pace_start'] + (c['pace_end']-c['pace_start'])*(step-1)/max(1,c['epochs']-1)
    u, v = prep['edge_index_ns']
    polarity = outputs['polarity']
    pol = (polarity[u]+polarity[v])*0.5
    # All loss arcs at the restored evaluation checkpoint; no gradient sampling.
    # This is instantaneous weight v_e, not a recurrent edge-state estimator.
    if c['ablation']=='full':
        cos = torch.cat([(outputs['z_global'][a]*outputs['z_local'][b]).sum(1)
                         for a,b in zip(u.split(4096),v.split(4096))])
        weights = (pace/((cos-pol).square()+0.25)).clamp(0,1)
        rule = 'HC-SPCL instantaneous v_e at selected epoch, evaluated on all loop-free arcs without dropout'
    elif c['ablation']=='naive_spcl':
        weights = torch.ones_like(pol)
        rule = 'Uniform naive-SPCL smoothness, unit weight for each arc'
    else:
        raise ValueError('Unregistered corruption variant')
    path = artifacts/'corruption.npz'
    np.savez_compressed(path, raw_edge_index=raw, raw_injected_mask=original_mask,
                        edge_index=prep['edge_index_ns'].numpy(), injected_mask=truth,
                        edge_weights=weights.numpy(), endpoint_polarity=pol.numpy(),
                        injection_seed=detail['seed'])
    diagnostic = corruption_metrics(weights.numpy(), truth)
    diagnostic.update(definition=rule+'. Positives are added arcs. Flag threshold is v_e < 0.999.',
                      epoch=step, pace=pace, persistent_confidence=False,
                      constant_scores=bool(weights.min()==weights.max()))
    return dict(corruption_intervention=detail, corruption_detection=diagnostic), path


@torch.no_grad()
def mechanism(model, prep, out, record, task):
    cfg = task['config']
    e = out['embedding']
    het, abundant, small, _ = model.protocol
    global_order = model.K if model.ablation != 'no_psgf' else 0
    local_order = min(2 if small else 5,model.K) if het else 3 if abundant else model.K
    weights, beta = model.series_weights()
    gamma_used = hasattr(model, 'theta_gamma') and model.ablation != 'no_rfa'
    direct = bool(het and prep['directed'])
    info = dict(heterophilic=het, sample_abundant=abundant, local_layers=local_order,
                global_series_order=global_order,
                dir_alpha=cfg['dir_alpha'], uses_direction=direct and model.ablation != 'undirected',
                directed_control_available=direct, basis=model.basis,
                beta_initial=cfg['beta_init'], beta_effective=float(beta[0]) if global_order else None,
                beta_mapping='0.88 * sigmoid(theta_beta); beta_initial is the input before scaling',
                power_series_weights=weights[0].tolist() if global_order else [],
                chebyshev_mix=float(torch.sigmoid(model.theta_spec_mix)) if global_order and model.basis=='mixture' else None,
                gamma_initial=cfg['gamma_init'], gamma_active=gamma_used,
                gamma_effective=([float(torch.sigmoid(model.theta_gamma)[i]) for i in ([1,2] if het else [0,1])]
                                 if gamma_used else []),
                dropped_axes=task['inactive_axes'], requested_axes=task['axes'],
                w_g=float(out['w_g']), w_att=float(out['w_att']),
                trained_epochs=record['epochs_run'])
    if model.basis=='mixture' and global_order:
        info.update(family_probabilities=model.family_logits[0].softmax(0).tolist(),
                    chebyshev_coefficients=(model.cheb_dct@F.relu(model.cheb_nodes)).tolist())
    if task['kind']=='sensitivity_gamma_beta':
        if gamma_used == ('gamma_initial' in task['inactive_axes']):
            raise RuntimeError('Unexpected gamma activity')
    if task['kind']=='sensitivity_tau_nue':
        info.update(nue_active=False, requested_nue=task['axes']['persistence_checkpoints'],
                    temperature=cfg['tau'])
    if task['kind']=='depth_spgcf' and e.shape[1]!=task['embedding_width']:
        raise RuntimeError('Unexpected SPGCF embedding width')
    return info


@torch.no_grad()
def capture_diagnostics(model, prep, out, record, task, intervention, directory, arrays):
    info = mechanism(model, prep, out, record, task)
    emb = out['embedding']
    op = prep['ops']['sym_nl']
    result = dict(mechanism=info, **energy(emb, op, prep['edge_index_ns']))
    result['embedding_definition'] = 'SPGCF returned concatenation of row-normalized h_glob and h_loc_proj'
    if task['kind']=='depth_spgcf':
        result['depth'] = dict(K=model.K, local_layers=info['local_layers'],
                               global_series_order=info['global_series_order'],
                               global_hidden=energy(emb[:, :model.d],op,prep['edge_index_ns']),
                               local_hidden=energy(emb[:, model.d:],op,prep['edge_index_ns']),
                               global_post_filter_logits=energy(out['logits_psgf'],op,prep['edge_index_ns']))
    files = {}
    if task['kind']=='quadratic_attention':
        att = model.global_attention
        arrays.update(attention_query=att.last_raw_query.numpy(), attention_key=att.last_raw_key.numpy(),
                      attention_kernel=np.asarray('scaled_dot_product_softmax'),
                      attention_scale=np.asarray(model.d**-0.5))
        result['attention'] = dict(kernel='exact scaled-dot-product softmax',
                                  query_chunk=att.query_chunk, dense_N_by_N_allocated=False,
                                  time_complexity='O(N^2 d)', space_complexity='O(256 N + Nd)',
                                  preservation='Matched SPGCF query, key, value, output and LayerNorm initialization')
    if intervention is not None:
        diagnostics, files['corruption'] = corrupt_diagnostics(
            task, prep, out, record, intervention, directory)
        result.update(diagnostics)
    return result, files

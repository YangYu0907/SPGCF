"""Validation-only calibrated model and ablations. See Appendix E."""
import argparse
import hashlib
import json
from pathlib import Path
import math
import calibrated as model
import protocol as dp
import diagnostics as diag
from cache_io import atomic_json
import torch

OPTIONS = model.OPTION_NAMES
RIDGE = ('ridge_relative_change', 'ridge_lambda', 'ridge_gate')
ROOT=Path(__file__).resolve().parents[1]
def check(ok,msg):
    if not ok:
        raise ValueError(msg)
def isolate_labels(prep, i):
    """Leave only train labels in the model input. The metric closes over validation targets."""
    tr, va, y = prep['masks'][i]
    check(not bool((tr & va).any()) and bool(tr.any()) and bool(va.any()), 'Overlapping/empty masks')
    check(bool((y[~(tr | va)] == -1).all()) and bool((y[tr | va] >= 0).all()),
          'Labels outside the train_val protocol')
    check(all(bool((yy == -1).all()) for k, (_, _, yy) in enumerate(prep['masks']) if k != i),
          'Labels exposed on an unrelated split')
    targets = y[va].clone()
    y[va] = -1
    check(bool((y[~tr] == -1).all()), 'Training label isolation failed')
    return tr, va, y, targets


def hash_tensor(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def diagnostics(candidate, out, prep, record, ablation, truth, score):
    """Use the validation-selected checkpoint and the training rule over all loop-free arcs."""
    import torch
    u, v = prep['edge_index_ns']
    step, epochs = record['best_epoch'], record['config']['epochs']
    check(ablation == 'full', 'The detector only runs in the registered Full arm')
    z, h = out['z_global'], out['z_local']
    cos = torch.cat([(z[a] * h[b]).sum(1) for a, b in zip(u.split(4096), v.split(4096))])
    polarity = out['polarity']
    pol = .5 * (polarity[u] + polarity[v])
    err = candidate.edge_residual(cos, pol)
    expected = torch.where(pol >= 0., torch.relu(pol-cos), torch.relu(cos-pol)).square()
    check(torch.equal(err, expected) and bool(torch.isfinite(err).all()),
          'Expected a finite one-sided polarity violation on every loss arc')
    q = float(candidate.edge_quantile(step, epochs))
    ve = candidate.edge_weights(err, step, epochs)
    rule = 'One-sided polarity violation, validation-selected quantile weights over all loss arcs'
    check(ve.shape == u.shape and bool(((ve >= 0) & (ve <= 1)).all()), 'Invalid edge weights')
    measure = score(ve.cpu().numpy(), truth)
    measure.update(epoch=step, q_t=q, detector_active=True, rule=rule,
                   zero_violation_fraction=float((err == 0.).double().mean()),
                   constant_scores=bool(ve.max() == ve.min()), edge_weight_sha256=hash_tensor(ve),
                   fraction_below_one=float((ve < 1).double().mean()),
                   fraction_below_cutoff=float((ve < measure['attenuation_threshold']).double().mean()))
    return measure



def run(name):
    torch.set_num_threads(4)
    task=json.loads((ROOT/'config/validation.json').read_bytes())[name]
    fp=json.loads((ROOT/'config/main.json').read_bytes())
    g,i,v=task['dataset'],task['split'],task['ablation']
    cfg=fp['config']
    cfg.update(cfg.pop('dataset_configs')[g])
    check(cfg.pop('hidden')==64 and cfg['seed_base']+i==task['seed'],'Unexpected seed or width')
    cfg['K_override']=cfg.pop('K')
    model.set_options(**task['options'])
    noisy=task['injection_seed'] is not None
    target=ROOT/'results/validation'/(name+'.json')
    if target.exists():
        raise FileExistsError(target)
    def progress(info):
        if info.get('epoch',0)%100==0:print(info,flush=True)
    prep=dp.load_golden_fix_prep(g,K=cfg['K_override'],label_access='train_val',split=i)
    try:
        tr,va,y,valid=isolate_labels(prep,i)
        truth=intervention=None
        if noisy:
            truth,intervention,_,_=diag.inject(prep,dict(
                fraction_of_original_edges=.10,injection_seed=task['injection_seed']))
            check(not intervention['labels_used_to_generate_noise'] and truth.any() and not truth.all(),'Bad injection')
        def metric(z, labels, mask):
            check(torch.equal(mask, va) and labels is y, 'Validation mask changed')
            check(bool(torch.isfinite(z[va]).all()), 'Nonfinite validation logits')
            return float((z[va].argmax(1) == valid).float().mean().item() * 100)

        records = []
        @torch.no_grad()
        def capture(rec, net, conf):
            check(not records and rec['seed'] == task['seed'] and rec['split'] == i and net.ablation == v,
                  'Unexpected checkpoint callback')
            net.eval()
            out = net(prep, conf)
            for field, key in [('val_score','logits'), ('validation_global','logits_g'),
                               ('validation_local','logits_l')]:
                check(abs(rec[field] - metric(out[key], y, va)) < 2e-5, 'Restored score mismatch: ' + field)
            rec['val_correct'] = int((out['logits'][va].argmax(1) == valid).sum())
            best = max(rec['validation_history'], key=lambda r: r['validation'])
            check(rec['best_epoch'] == best['epoch'] and rec['val_score'] == best['validation'],
                  'Unexpected validation selection')
            check(rec['config']['K'] == cfg['K_override'] and rec['options'] == task['options'],
                  'Model configuration mismatch')
            ds = rec['best_diagnostics']
            for key in ('w_g','w_att'):
                check(math.isfinite(ds[key]) and abs(ds[key] - float(out[key])) < 1e-6,
                      'Incorrect gate on restored model: ' + key)
            has_ridge = bool(rec['het_regime'] and task['options'][OPTIONS[4]])
            check(all((key in out) == has_ridge for key in RIDGE), 'Ridge path mismatch')
            if has_ridge:
                for key in RIDGE:
                    ds[key] = float(out[key])
                    check(math.isfinite(ds[key]), 'Nonfinite ridge diagnostic: ' + key)
                check(ds['ridge_lambda'] > 0. and ds['ridge_relative_change'] >= 0.,
                      'Invalid ridge scales')
            else:
                check(not any(key in ds for key in RIDGE), 'Unexpected inactive ridge diagnostics')
            edge = diagnostics(model, out, prep, rec, v, truth, diag.corruption_metrics) if noisy else None
            check(ds['w_g_train'] == 0.5 and ds['w_g_cal']==float(net.w_g_cal)==ds['w_g'],
                  'Checkpoint fusion mismatch')
            check(all(h['w_g_train']==0.5 and h['w_g']==h['w_g_cal'] and
                      0.0 <= h['w_g_cal'] <= 1.0 and h['nll_cal'] <= h['nll_neutral'] + 1e-7
                      for h in rec['validation_history']), 'NLL trace mismatch')
            check(not torch.is_grad_enabled() and not net.training, 'Invalid restore state')
            restore_nll=float(torch.nn.functional.cross_entropy(out['logits'][va].double(), valid))
            check(abs(restore_nll-ds['nll_cal'])<1e-5, 'Restored NLL mismatch')

            records.append((rec,edge))
        def calibrator(g_val,l_val):
            check(not torch.is_grad_enabled() and g_val.shape[0] == l_val.shape[0] == valid.numel(),
                  'Expected only detached validation logits')
            return model.calibrate_rms_nll(g_val,l_val,valid)
        model.eval_golden(prep, ablation=v, splits=[i], validation_metric_fn=metric, validation_calibrator=calibrator,
                          epoch_callback=progress, split_callback=capture, **cfg)

        (rec,edge),=records
        check(bool((y[~tr]==-1).all()),'Label isolation failed')
        atomic_json(target,dict(task=task,training=rec,edge_detection=edge,
                                corruption_intervention=intervention,label_access='train_val'))
        print(target,rec['val_score'])
    finally:
        dp.release_golden_fix_prep(prep)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--task',required=True)
    run(ap.parse_args().task)

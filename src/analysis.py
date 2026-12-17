"""Run one of the 1,442 planned matched component and sensitivity fits."""
from __future__ import annotations

import argparse
import collections
import datetime
import gc
import functools
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
VERSION = 'SPGCF'

PLAN = ROOT / 'config/analysis.json'
FREEZE = ROOT / 'config/main.json'
OUTPUT = ROOT / 'results/analysis'
CONTROLS = ROOT / 'results/benchmark/SPGCF/results'
LIMIT = 5 * 1024**3
EXPECTED = dict(ablation=360, depth_spgcf=240, basis=180, quadratic_attention=20,
                corruption=12, sensitivity_gamma_beta=270, sensitivity_tau_nue=270,
                sensitivity_pace=90)
def _read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def atomic(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name('.'+path.name+'.'+str(os.getpid())+'.tmp')
    with tmp.open('w', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def binding(path):
    return dict(path=str(path), sha256=sha(path))


def build_tasks():
    return _read(PLAN)['tasks']


def prepare():
    import train
    train.binding()
    spec = _read(PLAN)
    if spec['main_sha256'] != sha(FREEZE):
        raise RuntimeError("Main configuration changed")
    for name, expected in spec['source_sha256'].items():
        if sha(ROOT / name) != expected:
            raise RuntimeError("Analysis source changed: " + name)
    rows = spec['tasks']
    counts = collections.Counter()
    for r in rows:
        counts[r['kind']] += len(r['split_indices'])
    if len(rows) != 155 or counts != EXPECTED:
        raise RuntimeError("Analysis inventory mismatch")
    return dict(spec, freeze_manifest=binding(FREEZE))


def result_path(task_id, split):
    return OUTPUT / task_id / f'split_{split:02d}.json'


def build_jobs():
    return [dict(id=f"analysis__{t['task_id']}__s{i:02d}", kind='analysis',
                 task_id=t['task_id'], task=t, dataset=t['dataset'], split=i,
                 seed=t['config']['seed_base']+i, model_version=VERSION,
                 expected_result=str(result_path(t['task_id'], i)))
            for t in build_tasks() for i in t['split_indices']]


@functools.lru_cache(maxsize=2)
def _plan_digest(size, mtime_ns):
    return sha(PLAN)


def is_done(job, verify_artifacts=False):
    task, i = job['task'], job['split']
    path = result_path(task['task_id'],i)
    if not path.exists():
        return False
    r = _read(path)
    stat = PLAN.stat()
    if (r.get('status')!='completed' or not r.get('formal_suite_results') or
        r.get('model_version')!=VERSION or r.get('task_id')!=task['task_id'] or
        r.get('configuration_sha256')!=task['configuration_sha256'] or
        r.get('analysis_plan_sha256')!=_plan_digest(stat.st_size, stat.st_mtime_ns) or r.get('split')!=i or
        r.get('seed')!=task['config']['seed_base']+i or
        r.get('final_test',{}).get('used_for_selection') is not False):
        raise RuntimeError(f'Invalid analysis result {path}')
    if verify_artifacts:
        for a in r['artifacts'].values():
            if sha(a['path'])!=a['sha256']:
                raise RuntimeError('Analysis artifact changed: '+a['path'])
    return True


def _control(name, i):
    return CONTROLS/f'main__{name}__s{i:02d}.json'


def _check_main(task, split):
    path = _control(task['dataset'],split)
    import train as official
    ref = next(x for x in official.tasks() if x['dataset']==task['dataset'] and x['split']==split)
    main = official.validate_result(official.OUTPUT, ref, official.binding(), artifacts=False)
    if (main is None or main.get('status')!='completed' or main.get('model_version')!=VERSION or
        main.get('training',{}).get('seed')!=task['config']['seed_base']+split or
        main.get('final_test',{}).get('used_for_selection') is not False):
        raise RuntimeError('Incomplete or unmatched SPGCF control')
    return path, main


def _run(task, i, command, metadata, control_path, main, directory, progress_path):
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name]=str(command.threads)
    os.environ['KMP_BLOCKTIME']='0'
    import train as official
    import psutil
    import spgcf as model
    import numpy as np
    import torch
    import protocol as protocol
    import diagnostics as diag
    process = psutil.Process()
    execution = official.set_execution(command.threads,command.affinity)
    start = time.perf_counter()
    c = task['config']
    prep = None
    peak = 0

    def memory():
        nonlocal peak
        m = process.memory_info()
        peak = max(peak, getattr(m, 'private', m.rss), getattr(m, 'peak_pagefile', 0))
        if peak>LIMIT:
            raise MemoryError('SPGCF analysis process exceeded 5 GiB.')
        return {'rss_bytes':m.rss, 'private_bytes':getattr(m, 'private', m.rss),
                'peak_rss_bytes':getattr(m, 'peak_wset', peak), 'peak_private_bytes':peak}

    def progress(update):
        sample = dict(task_id=task['task_id'], pid=process.pid, split=i, utc=now(),
                      **memory())
        sample.update(update)
        atomic(progress_path, sample)
        if sample.get('epoch')==1 or sample.get('epoch',-1)%50==0:
            print('PROGRESS', json.dumps(sample), flush=True)

    try:
        prep = protocol.load_golden_fix_prep(task['dataset'], K=c['K'], label_access='train_val', split=i)
        execution = official.set_execution(command.threads,command.affinity)
        md = prep['metadata']
        if (md['label_access']!='selected_split_train_val' or md['selected_split']!=i or
                md['split_sha256'] != main['dataset_metadata']['split_sha256']):
            raise RuntimeError('Unmatched validation or data split')
        tr, va, y = prep['masks'][i]
        if (bool((y[~(tr|va)]!=-1).any()) or bool((y[tr|va]<0).any()) or
                any(bool((m[2]!=-1).any()) for j,m in enumerate(prep['masks']) if i!=j)):
            raise RuntimeError('Label visibility mismatch')
        truth = diag.inject(prep, task['corruption']) if task['kind']=='corruption' else None
        quadr = task['kind']=='quadratic_attention'
        factory = diag.quadratic_factory(task['query_chunk']) if quadr else None
        prepared = time.perf_counter()-start
        progress({'stage':'train_val'})
        row = None

        @torch.no_grad()
        def capture(record, model, prior):
            nonlocal row
            if row is not None or int(record['split'])!=i or record['seed']!=c['seed_base']+i:
                raise RuntimeError('Unexpected validation callback')
            model.eval()
            out = model(prep, prior)
            metric = prep['metric']
            if metric != 'accuracy':
                raise ValueError('The 1,442-task inventory uses only accuracy')
            validation = official.metric(out['logits'],y,va,metric)
            if abs(validation-record['val_score'])>2e-5 or not np.isfinite(validation):
                raise ValueError('Validation replay mismatch')
            # First final-label access follows restoration, with no further selection.
            mask, test_y = protocol.load_test_labels(prep,i)
            test = protocol.classification_metric(out['logits'][mask],test_y,metric)
            if not np.isfinite(test):
                raise ValueError('Non-finite test metric')
            times = []
            for _ in range(5):
                t0 = time.perf_counter()
                model(prep, prior)
                times.append(1000*(time.perf_counter()-t0))
            eff = dict(parameters=sum(p.numel() for p in model.parameters()),
                       parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),
                       preparation_s=prepared, inference_all_ms=times, inference_ms=statistics.mean(times))
            arrays = dict(predictions=out['logits'].argmax(1).numpy(), test_mask=mask.numpy(),
                          train_mask=tr.numpy(), validation_mask=va.numpy(),
                          test_indices=torch.where(mask)[0].numpy(), test_y=test_y.numpy(),
                          test_probabilities=out['logits'][mask].softmax(1).numpy(),
                          best_confidence=prior.numpy())
            for key in ('logits','logits_g','logits_l','polarity'):
                arrays[key] = out[key].numpy()
            if i==0 or task['kind']=='depth_spgcf':
                for key in ('z_global','z_local','attention_input','embedding'):
                    arrays[key] = out[key].numpy()
            diagnostics, files = diag.capture_diagnostics(model,prep,out,record,task,truth,directory,arrays)
            files['checkpoint'] = directory/'best_checkpoint.pt'
            torch.save(dict(model_state_dict=model.state_dict(), best_confidence=prior,
                            task=task, split=i, config=c, training_record=record,
                            analysis_plan_sha256=metadata['analysis_plan_sha256']), files['checkpoint'])
            files['predictions'] = directory/'best_outputs.npz'
            np.savez_compressed(files['predictions'],**arrays)
            base = main['final_test']['score_percent']
            paired = dict(**binding(control_path), test_score=base,
                          test_delta_pp=test-base, direction='analysis minus matched SPGCF full',
                          comparison_scope='same graph split and initialization seed',
                          parameters=main['efficiency']['parameters'],
                          inference_ms=main['efficiency']['inference_ms'],
                          training_s=main['training']['training_s'], epoch_ms=main['training']['epoch_ms'])
            row = dict(status='completed', formal_suite_results=True, model_version=VERSION,
                       task_id=task['task_id'], task=task, config=c, kind=task['kind'],
                       configuration_sha256=task['configuration_sha256'],
                       dataset=task['dataset'], dataset_metadata=md, split_sha256=md['split_sha256'],
                       split=i, seed=record['seed'], training=record,
                       validation=dict(score_percent=validation, metric=metric, best_epoch=record['best_epoch']),
                       final_test=dict(metric=metric,score_percent=test,used_for_selection=False),
                       matched_main=paired, test_score=test, accuracy=test, val_score=validation,
                       training_s=record['training_s'], epoch_ms=record['epoch_ms'],
                       inference_ms=eff['inference_ms'], parameters=eff['parameters'],
                       model_mb=eff['parameter_bytes']/1e6, efficiency=eff,
                       artifacts={k:binding(f) for k,f in files.items()}, **diagnostics, **metadata)

        options = dict(c)
        options['K_override'] = options.pop('K')
        if options.pop('hidden')!=64:
            raise RuntimeError('Unexpected SPGCF hidden width')
        model.eval_golden(prep, splits=[i], split_callback=capture, epoch_callback=progress,
                      validation_metric_fn=lambda logits, labels, mask:official.metric(logits,labels,mask,prep['metric']),
                      model_factory=factory, **options)
        if row is None:
            raise RuntimeError('Missing restored analysis checkpoint')
        measurements = memory()
        row['efficiency'].update(measurements)
        row.update(peak_rss_mb=measurements['peak_rss_bytes']/1e6,
                   wall_s=time.perf_counter()-start, completed_utc=now(),
                   execution=execution)
        return row
    finally:
        if prep is not None:
            protocol.release_golden_fix_prep(prep)
        gc.collect()


def _aggregate(task):
    """Emit the legacy records layout for downstream tables and plots."""
    rows = []
    for i in task['split_indices']:
        f = result_path(task['task_id'], i)
        if not f.exists():
            return
        r = _read(f)
        if (r['analysis_plan_sha256']!=sha(PLAN) or r['status']!='completed'
                or r['configuration_sha256']!=task['configuration_sha256'] or r['split']!=i):
            raise RuntimeError('Inconsistent per-split evidence')
        rows.append(r)
    scores = [r['test_score'] for r in rows]
    print('TASK_COMPLETE', task['task_id'], len(scores), flush=True)
    atomic(f.parent/'result.json',dict(status='complete',task=task,model_version=VERSION,
           metadata=rows[0]['dataset_metadata'],split_sha256=rows[0]['split_sha256'],
           planned_splits=len(scores),records=rows,test_mean=statistics.mean(scores),
           test_std=statistics.stdev(scores) if len(scores)>1 else None))


def run_one(command):
    from memory_limit import install_process_private_cap
    cap = install_process_private_cap(LIMIT)
    plan = prepare()
    task = next((t for t in plan['tasks'] if t['task_id']==command.task_id),None)
    i = command.split
    if task is None or i not in task['split_indices']:
        raise ValueError('Unregistered analysis fit')
    path = result_path(task['task_id'], i)
    progress_path = path.with_suffix('.progress.json')
    hold = path.with_suffix('.resource_hold.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    # The OS releases byte-range locks on process exit, including a hard crash.
    with path.with_suffix('.lock').open('a+b') as handle:
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if is_done({'task':task,'split':i}, verify_artifacts=True):
            if not (path.parent/'result.json').exists():
                _aggregate(task)
            print('SKIP_COMPLETED', path, flush=True)
            return
        if hold.exists():
            raise RuntimeError('An earlier memory failure is on hold for this fit. '+str(hold))
        control_path, main = _check_main(task,i)
        directory = path.parent/f'artifacts_s{i:02d}'/str(time.time_ns())
        directory.mkdir(parents=True,exist_ok=False)
        metadata = dict(started_utc=now(), cap_bytes=LIMIT, process_cap=cap,
                        freeze_manifest=plan['freeze_manifest'], analysis_plan_sha256=sha(PLAN))
        try:
            row = _run(task,i,command,metadata,control_path,main,directory,progress_path)
            atomic(path,row)
            _aggregate(task)
            print('COMPLETED', task['task_id'], i, flush=True)
        except Exception as e:
            mem = isinstance(e,MemoryError) or any(t in str(e).lower() for t in (
                'defaultcpuallocator','not enough memory','out of memory','allocate memory',
                'paging file','winerror 1455','memoryerror'))
            failure = dict(task=task,split=i,time=now(),exception=repr(e),
                           traceback=traceback.format_exc(),resource_hold=mem,**metadata)
            atomic(directory/'failure.json',failure)
            if mem:
                atomic(hold,failure)
            raise


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan', action='store_true')
    mode.add_argument('--task-id')
    parser.add_argument('--split',type=int)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--affinity',default='')
    args=parser.parse_args()
    if args.plan:
        p = prepare()
        print(p['task_count'],p['total'],PLAN)
        return
    if args.split is None or args.threads<1:
        parser.error('A registered --split and positive thread count are required')
    args.affinity = list(map(int,args.affinity.split(','))) if args.affinity else []
    run_one(args)


if __name__ == '__main__':
    main()

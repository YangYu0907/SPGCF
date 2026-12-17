"""One SPGCF fit, using only the validation score for model selection."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback
from datetime import datetime, timezone

PROJECT = Path(__file__).resolve().parents[1]
from contextlib import nullcontext

VERSION = 'SPGCF'
PLAN = FREEZE = PROJECT / 'config/main.json'
OUTPUT = PROJECT / 'results/benchmark/SPGCF'
CAP = 5 * 1024**3
CONFIG = json.loads(PLAN.read_text(encoding='utf8'))['config']
TABLE = CONFIG['dataset_configs']


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def atomic_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    with temp.open('w',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(temp,path)



def tasks():
    return read(PLAN)['tasks']


def info(path):
    return dict(path=str(path), sha256=digest(path))


def binding():
    specification = read(PLAN)
    for name, expected in specification['source_sha256'].items():
        if digest(PROJECT / name) != expected:
            raise RuntimeError("Source changed: " + name)
    return dict(model_version=VERSION, plan_sha256=digest(PLAN), freeze_manifest=info(PLAN),
                source_sha256=specification['source_sha256'])


def validate_result(output,task,binding,artifacts=True):
    path=output/'results'/(task['id']+'.json')
    if not path.exists():return None
    r=read(path)
    if not (r['status']=='completed' and r['record_kind']=='formal_main_model_split' and r['task']==task
            and r['source_binding_sha256']==fingerprint(binding)
            and r['model_version']==VERSION and r['scientific_config']==CONFIG
            and r['freeze_manifest']==binding['freeze_manifest'] and r['formal_suite_results'] is True
            and r['final_test']['used_for_selection'] is False and r['model_config']==TABLE[task['dataset']]
            and r['dataset_metadata']['split_sha256']==read(PLAN)['split_sha256'][task['id']]
            and len(r['efficiency']['inference_all_ms'])==5 and r['efficiency']['peak_private_bytes']<=CAP):
        raise RuntimeError('Invalid SPGCF result: '+task['id'])
    if artifacts:
        for item in r['artifacts'].values():
            if info(item['path'])!=item:raise RuntimeError('Artifact mismatch: '+item['path'])
    return r
def set_execution(threads, affinity):
    import psutil
    import torch
    torch.set_num_threads(threads)
    process = psutil.Process()
    if affinity:
        process.cpu_affinity(affinity)
    return {'threads': torch.get_num_threads(),
            'affinity': process.cpu_affinity() if hasattr(process, 'cpu_affinity') else None,
            'memory_measure': 'private commit' if os.name == 'nt' else 'sampled RSS'}


class MemorySampler:
    def __init__(self,path,task_id):
        import psutil
        self.process=psutil.Process();self.path=path;self.task_id=task_id
        self.peak_rss=0;self.peak_private=0;self.stop=threading.Event()
        self.thread=threading.Thread(target=self.loop,daemon=True)
    def sample(self):
        m=self.process.memory_info();self.peak_rss=max(self.peak_rss,m.rss)
        self.peak_private=max(self.peak_private,getattr(m,'private',m.rss),getattr(m,'peak_pagefile',0))
        cpu=self.process.cpu_times()
        atomic_json(self.path,{'task_id':self.task_id,'updated_utc':now(),'pid':os.getpid(),
                    'rss_bytes':m.rss,'peak_rss_bytes':self.peak_rss,'peak_private_bytes':self.peak_private,
                    'cpu_s':cpu.user+cpu.system})
    def loop(self):
        while not self.stop.wait(10): self.sample()
    def __enter__(self): self.sample();self.thread.start();return self
    def __exit__(self,*exc): self.stop.set();self.thread.join();self.sample()


def metric(logits,labels,mask,kind):
    import torch
    if kind=='roc_auc':
        from sklearn.metrics import roc_auc_score
        return float(100*roc_auc_score(labels[mask].numpy(),torch.softmax(logits[mask],dim=1)[:,1].numpy()))
    return float((logits[mask].argmax(1)==labels[mask]).float().mean().item()*100)


def run_task(output,task,binding,args):
    old=validate_result(output,task,binding)
    if old is not None:
        print('SKIP_COMPLETED '+task['id'],flush=True);return old
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name]=str(args.threads)
    os.environ['KMP_BLOCKTIME']='0';os.environ['PYTHONDONTWRITEBYTECODE']='1'
    sys.dont_write_bytecode=True
    model_module=importlib.import_module('spgcf')
    cfg=TABLE[task['dataset']]
    memory_context=nullcontext()
    if task['dataset']=='ogbn_arxiv':
        import arxiv_memory as mem
        memory_context=mem.install(model_module)
    protocol=importlib.import_module('protocol')
    import numpy as np
    import torch
    import torch.nn.functional as F
    execution=set_execution(args.threads,args.affinity)
    artifacts=output/'artifacts'/task['id'];artifacts.mkdir(parents=True,exist_ok=True)
    prep=None;result=None;start=time.perf_counter();started=now()
    lock=output/'locks'/f"{task['id']}.lock"
    lock.parent.mkdir(parents=True,exist_ok=True)
    try:
        if lock.exists():
            import psutil
            prior=read(lock)
            try: alive=abs(psutil.Process(prior['pid']).create_time()-prior['create_time'])<.01
            except psutil.NoSuchProcess: alive=False
            if alive: raise RuntimeError('Task already active: '+task['id'])
            lock.rename(lock.with_name(lock.name+'.stale.'+str(time.time_ns())))
        import psutil
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        with os.fdopen(fd,'w',encoding='utf-8') as f: json.dump({'pid':os.getpid(),'create_time':psutil.Process().create_time()},f)
        # Artifacts from an interrupted attempt are retained; only the lock owner may move them.
        for p in list(artifacts.iterdir()):
            if p.is_file() and '.incomplete.' not in p.name:
                p.rename(p.with_name(p.name+'.incomplete.'+str(time.time_ns())))
        print('START '+task['id'],flush=True)
        with MemorySampler(output/'heartbeats'/f"{task['id']}.json",task['id']) as memory:
            prep=protocol.load_golden_fix_prep(task['dataset'],K=CONFIG['K'],label_access='train_val',split=task['split'])
            execution=set_execution(args.threads,args.affinity)
            meta=prep['metadata']
            if not (meta['selected_split']==task['split'] and meta['label_access']=='selected_split_train_val'
                   and meta['split_sha256']==read(PLAN)['split_sha256'][task['id']]):
                raise RuntimeError('Split mismatch')
            tr,va,y=prep['masks'][task['split']]
            if not bool((y[~(tr|va)]==-1).all()):raise RuntimeError('Unexpected labels in training prep')
            if cfg['local_conv'] in ('dir_gat_sep','dir_sage'):
                model_module.prepare_sage_operators(prep)
            prepare_s=time.perf_counter()-start
            def capture(record,model,best_confidence):
                nonlocal result
                model.eval()
                with torch.no_grad():
                    out=model(prep,best_confidence)
                    tr,va,y=prep['masks'][task['split']]
                    restored_val=metric(out['logits'],y,va,prep.get('metric','accuracy'))
                    expected=float(record.get('val_score',record.get('validation_best',restored_val)))
                    if abs(restored_val-expected)>2e-5: raise RuntimeError(f'Best-state validation mismatch: {restored_val} != {expected}')
                    # First held-out label access occurs after the final best state is selected/restored.
                    test_mask,test_y=protocol.load_test_labels(prep,task['split'])
                    all_test_y=torch.full((prep['n'],),-1,dtype=torch.long)
                    all_test_y[test_mask]=test_y
                    test_score=metric(out['logits'],all_test_y,test_mask,prep.get('metric','accuracy'))
                    checkpoint=artifacts/'best_checkpoint.pt'
                    torch.save({'model_state_dict':model.state_dict(),'best_confidence':best_confidence,
                               'task':task,'config':CONFIG,'training_record':record,
                               'source_binding_sha256':fingerprint(binding)},checkpoint)
                    arrays={'logits':out['logits'].detach().cpu().numpy(),
                            'predictions':out['logits'].argmax(1).cpu().numpy(),
                            'train_mask':tr.numpy(),'validation_mask':va.numpy(),'test_mask':test_mask.numpy(),
                            'test_labels':test_y.numpy(),'best_confidence':best_confidence.cpu().numpy()}
                    for key in ('z_global','z_local','polarity','attention_input','embedding','logits_g','logits_l','relation_weights'):
                        if isinstance(out.get(key),torch.Tensor): arrays[key]=out[key].detach().cpu().numpy()
                    predictions=artifacts/'best_outputs.npz';np.savez_compressed(predictions,**arrays)
                    # Diagnostics are derived from existing best-state outputs, never extra training RNG.
                    edge=prep['edge_index_ns'];u,v=edge
                    polarity=out['polarity'];endpoint_pol=.5*(polarity[u]+polarity[v])
                    edge_file=artifacts/'edge_diagnostics.npz'
                    np.savez_compressed(edge_file,edge_index=edge.numpy(),endpoint_polarity=endpoint_pol.cpu().numpy())
                    mechanism={key:float(out[key].detach().cpu()) for key in ('w_g','w_att') if key in out}
                    if out.get('relation_weights') is not None:
                        mechanism['relation_names']=list(prep['relation_names'])
                        mechanism['relation_weights']=out['relation_weights'].detach().cpu().tolist()
                        mechanism['relation_axes']=['global','local']
                    mechanism['edge_export_note']='endpoint polarity only; no persistent curriculum edge weights exist in this configuration'
                    del out, arrays, endpoint_pol, polarity, edge, u, v, all_test_y
                    times=[]
                    for _ in range(5):
                        t=time.perf_counter();model(prep,best_confidence);times.append((time.perf_counter()-t)*1000)
                    result={'status':'completed','candidate':VERSION,'record_kind':'formal_main_model_split',
                            'model_version':VERSION,'formal_job_id':task['id'],'freeze_manifest':binding['freeze_manifest'],
                            'model_config':cfg,'process_cap':args.cap,
                            'task':task,'scientific_config':CONFIG,'source_binding_sha256':fingerprint(binding),
                            'dataset_metadata':prep.get('metadata',{}),'validation':{'metric':prep.get('metric','accuracy'),
                            'score_percent':restored_val,'best_epoch':record.get('best_epoch')},
                            'final_test':{'metric':prep.get('metric','accuracy'),'score_percent':test_score,'used_for_selection':False},
                            'training':record,'mechanism':mechanism,'efficiency':{'parameters':sum(p.numel() for p in model.parameters()),
                            'state_dict_bytes':sum(t.numel()*t.element_size() for t in model.state_dict().values()),
                            'parameter_bytes':sum(p.numel()*p.element_size() for p in model.parameters()),
                            'parameter_MB':sum(p.numel()*p.element_size() for p in model.parameters())/1e6,'inference_ms':float(np.mean(times)),
                            'inference_all_ms':times,'preparation_s':prepare_s},'execution':execution,
                            'artifacts':{name:{'path':str(path),'sha256':digest(path)} for name,path in
                            [('checkpoint',checkpoint),('predictions',predictions),('edge_diagnostics',edge_file)]},
                            'formal_suite_results':True,'started_utc':started}
            def epoch_progress(info):
                atomic_json(output/'training_progress'/f"{task['id']}.json",{'task_id':task['id'],'updated_utc':now(),**info})
                if info['epoch']==1 or info['epoch']%50==0:
                    print(f"EPOCH {task['id']} epoch={info['epoch']} best_val={info['best_validation']:.6f}% elapsed_s={info['elapsed_s']:.1f}",flush=True)
            with memory_context as overlay:
                model_module.eval_golden(prep,ablation=task['ablation'],K_override=CONFIG['K'],splits=[task['split']],
                    epochs=CONFIG['epochs'],patience=CONFIG['patience'],basis=CONFIG['basis'],gamma_init=CONFIG['gamma_init'],
                    beta_init=CONFIG['beta_init'],tau=CONFIG['tau'],pace_start=CONFIG['pace_start'],pace_end=CONFIG['pace_end'],
                    seed_base=CONFIG['seed_base'],split_callback=capture,
                    validation_metric_fn=lambda logits,labels,mask:metric(logits,labels,mask,prep.get('metric','accuracy')),
                    epoch_callback=epoch_progress,**cfg)
                if overlay is not None:
                    evidence=overlay.evidence()
                    if not all(evidence['checkpoint_calls'].values()):
                        raise RuntimeError('Required activation replay path was not used')
                    result['execution_memory_profile']=evidence
            if result is None: raise RuntimeError('Training completed without best-state callback.')
        result['efficiency'].update(peak_rss_bytes=memory.peak_rss,peak_private_bytes=memory.peak_private)
        if not 0 < memory.peak_private<=CAP:raise RuntimeError('Peak commit outside memory cap')
        if result['training']['seed']!=task['seed']:raise RuntimeError('Seed mismatch')
        if (output/'results'/f"{task['id']}.json").exists():raise RuntimeError('Duplicate export')
        result.update(completed_utc=now(),wall_s=time.perf_counter()-start)
        atomic_json(output/'results'/f"{task['id']}.json",result)
        print(f"COMPLETE {task['id']} val={result['validation']['score_percent']:.6f}% best_epoch={result['validation']['best_epoch']} wall_s={result['wall_s']:.2f}",flush=True)
        return result
    except Exception as exc:
        atomic_json(output/'failures'/f"{task['id']}__{time.time_ns()}.json",{'task':task,'failed_utc':now(),'error':repr(exc),'traceback':traceback.format_exc()})
        raise
    finally:
        if prep is not None: protocol.release_golden_fix_prep(prep)
        if lock.exists() and read(lock).get('pid')==os.getpid(): lock.unlink()
        gc.collect()



def main():
    import faulthandler
    from memory_limit import install_process_private_cap
    faulthandler.enable()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task-id', '--run-task', choices=[t['id'] for t in tasks()], required=True)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--affinity', help='Optional comma-separated CPU identifiers')
    args = p.parse_args()
    if args.threads < 1:
        p.error('Use at least one CPU thread')
    args.affinity = [int(i) for i in args.affinity.split(',')] if args.affinity else []
    task = next(t for t in tasks() if t['id'] == args.task_id)
    b = binding()
    if validate_result(OUTPUT, task, b):
        return
    if task['dataset'] == 'roman_empire':
        os.environ.update(read(PLAN)['roman_allocator'])
    args.cap = install_process_private_cap(CAP)
    run_task(OUTPUT, task, b, args)
    validate_result(OUTPUT, task, b)


if __name__ == '__main__':
    main()

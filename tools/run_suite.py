"""List or run a fixed set of training jobs in separate processes."""
import argparse
import csv
from pathlib import Path
import json
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]

def jobs(group):
    read = lambda name: json.loads((ROOT / 'config' / (name + '.json')).read_bytes())
    if group == 'main':
        for t in read('main')['tasks']:
            yield t['dataset'], ['src/train.py','--task-id',t['id']]
    elif group == 'validation':
        for name,t in read('validation').items():
            yield t['dataset'], ['src/validate.py','--task',name]
    elif group == 'baselines':
        with (ROOT/'reference/folds.csv').open(encoding='utf-8-sig',newline='') as stream:
            for row in csv.DictReader(stream):
                g,method,s=row['dataset'],row['method'],row['split']
                if method!='SPGCF':
                    yield g, ['src/run_baselines.py','--method',method,'--graph',g,'--split',s]
    else:
        for t in read('analysis')['tasks']:
            for s in t['split_indices']:
                yield t['dataset'], ['src/analysis.py','--task-id',t['task_id'],'--split',str(s)]

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('group',choices=['main','baselines','validation','analysis'])
    ap.add_argument('--graph')
    ap.add_argument('--run',action='store_true',help='Launch jobs sequentially. The default lists commands only.')
    args=ap.parse_args()
    todo=[cmd for g,cmd in jobs(args.group) if args.graph in (None,g)]
    if not todo: ap.error('No registered jobs match this selection.')
    for cmd in todo:
        print('python',' '.join(cmd),flush=True)
        if args.run:subprocess.run([sys.executable,'-B',*cmd],cwd=ROOT,check=True)
    print(len(todo),'jobs')

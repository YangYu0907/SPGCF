"""Verify published inputs and matching split identifiers without training or downloads."""
import ast
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def read(name):
    return json.loads((ROOT/name).read_bytes())

def records(name):
    with (ROOT/'reference'/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def check_files(entries, prefix=''):
    for name, expected in entries.items():
        file = ROOT/prefix/name
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f'File mismatch: {file}')

def main():
    for folder in ['src','tools','tests','plotting']:
        for file in (ROOT/folder).rglob('*.py'):
            ast.parse(file.read_bytes(),filename=str(file))
    plan = read('config/main.json')
    analyses = read('config/analysis.json')
    check_files(plan['source_sha256'])
    check_files(analyses['source_sha256'])
    check_files({'config/main.json':analyses['main_sha256']})
    check_files(read('plotting/inputs.json'), 'plotting')
    assert sum(len(v['split_indices']) for v in analyses['tasks']) == 1442
    formal = {(x['dataset'],x['split']):x for x in plan['tasks']}
    assert len(formal) == 135
    val = read('config/validation.json')
    verify = records('validation.csv')
    assert len(verify)==len(val)==177 and {v['task'] for v in verify} == set(val)
    folds = records('folds.csv')
    recipes = read('config/baselines.json')
    seen = set()
    for row in folds:
        graph, split, method = row['dataset'],int(row['split']),row['method']
        key = (graph,split,method)
        assert key not in seen, key
        seen.add(key)
        task = formal[graph,split]
        assert int(row['seed']) == task['seed']
        assert row['mask_id'] == plan['split_sha256'][task['id']], key
        assert method=='SPGCF' or graph in recipes[method]
    assert len(seen)==1981 and Counter(x[2] for x in seen)['SPGCF']==135
    assert len(read('plotting/work/abl.json'))==33
    print('Checked source and plot digests, 135 main runs, 1,981 matched fold records,')
    print('177 validation runs, 33 active contrasts and 1,442 planned analyses.')

if __name__=='__main__':
    main()

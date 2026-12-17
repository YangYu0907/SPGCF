"""Repeat the four split-zero validation fits used to choose a LINKX architecture."""
import argparse
from pathlib import Path
import json
import gc

from run_baselines import run_one
import data_protocol as dp
from baseline_models import release_baseline_caches

ROOT = Path(__file__).resolve().parents[1]

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('graph', choices=['chameleon','squirrel','cora'])
    graph = ap.parse_args().graph
    base = json.loads((ROOT/'config/baselines.json').read_bytes())['LINKX'][graph]
    work = ROOT/'results/linkx_screen'/graph
    work.mkdir(exist_ok=True, parents=True)
    data = dp.load_dataset(graph, label_access='train_val', split=0)
    records = []
    try:
        for width in (128,256):
            for layers in (2,3):
                name = f'h{width}_l{layers}'
                save = work/(name+'.json')
                cfg = dict(base, hidden=width, layers=layers, validation_only=True,
                           progress=True, artifact_root=str(work/name))
                for k in ('selected_validation_source','repair_candidate_id'):
                    cfg.pop(k,None)
                if not save.exists():
                    result = run_one('LINKX',data,0,cfg,work)
                    assert result['test_score'] is None
                    dp.atomic_json(save,result)
                    del result
                    gc.collect()
                    release_baseline_caches()
                rec = json.loads(save.read_bytes())
                assert rec['test_score'] is None and rec['split_sha256']==data['metadata']['split_sha256']
                records.append((-rec['val_score'],rec['params'],width,layers,name))
    finally:
        dp.release_dataset(data)
    best = min(records)
    print(graph, 'selected', best[-1], 'validation', -best[0],
          'paper setting',base['hidden'],base['layers'])

if __name__ == '__main__':
    main()

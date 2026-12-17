"""Recover the six-graph paired test ablations and the two exploratory adjustments."""
import csv
from pathlib import Path
from statistics import fmean, stdev
from collections import defaultdict
import json
import math
import argparse
from compare import signed_rank, holm

root = Path(__file__).resolve().parents[1]

def from_runs(item):
    graph, arm = item['dataset'], item['ablation']
    full, alt = [], []
    for i in range(10):
        a = json.loads((root / f'results/benchmark/SPGCF/results/main__{graph}__s{i:02d}.json').read_bytes())
        b = json.loads((root / f'results/analysis/ablation_{graph}_{arm}/split_{i:02d}.json').read_bytes())
        size = a['dataset_metadata']['split_sizes'][i]['test']
        for obj, dest in [(a, full), (b, alt)]:
            pct = obj['final_test']['score_percent']
            dest.append(round(pct * size / 100) * 100 / size)
    return full, alt

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--local', action='store_true', help='Use completed local training outputs')
    local = ap.parse_args().local
    families = defaultdict(list)
    rows = []
    source = json.loads((root / 'plotting/work/abl.json').read_bytes())
    for item in source:
        assert item['active'] and item['n'] == 10
        a, b = from_runs(item) if local else (item['full_scores'], item['variant_scores'])
        diff = [round(x-y,10) for x,y in zip(a,b,strict=True)]
        sr = signed_rank(diff)
        if not local:
            assert math.isclose(item['p_raw'],sr['p_raw'],abs_tol=1e-12),item['dataset']
        row = dict(dataset=item['dataset'], ablation=item['ablation'], score=fmean(b),
                   sd=stdev(b), delta=fmean(diff), delta_sd=stdev(diff),
                   **{k:sr[k] for k in ('wins','ties','losses','p_raw')})
        rows.append(row)
        families[item['dataset']].append(row)
    for family in families.values():
        for row, p in zip(family, holm([r['p_raw'] for r in family])):
            row['p_holm_graph'] = p
    q = 1.
    for i, row in reversed(list(enumerate(sorted(rows,key=lambda r:r['p_raw']),1))):
        q = min(q, row['p_raw'] * len(rows) / i)
        row['q_bh_all'] = q
    if not local:
        for item, row in zip(source, rows):
            assert math.isclose(item['p_holm'],row['p_holm_graph'],abs_tol=1e-12)
    out=root/'results'/('local_ablations.csv' if local else 'reference_ablations.csv')
    out.parent.mkdir(exist_ok=True)
    with out.open('w',encoding='utf8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(len(rows),'active contrasts written to',out)

if __name__=='__main__':
    main()

"""Rebuild the SPGCF–LSGNN graph-level diagnostics from the extracted research data."""
import argparse
import csv
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np

DRAWS, BLOCK, SEED = 2_000_000, 20_000, 20261224
RADII = (0.5, 1.0)
STRENGTHS = (1.0, 0.5)


def csv_out(dest, records):
    with dest.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, records[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def load_differences(source, graphs):
    values = defaultdict(dict)
    with (source / 'folds.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['method'] not in ('SPGCF', 'LSGNN') or r['dataset'] not in graphs:
                continue
            v = values[r['dataset'], r['method']]
            key = (int(r['split']), r['split_sha256'], r['metric'])
            assert key not in v
            v[key] = float(r['test_pct'])
    rows = {}
    for g in graphs:
        a, b = values[g, 'SPGCF'], values[g, 'LSGNN']
        assert a.keys() == b.keys() and len(a) == (5 if g == 'ogbn_arxiv' else 10)
        metric = 'roc_auc' if g == 'minesweeper' else 'accuracy'
        assert all(k[2] == metric for k in a)
        x, y = st.mean(a.values()), st.mean(b.values())
        rows[g] = dict(graph=g, metric=metric, runs=len(a), spgcf_pct=x, lsgnn_pct=y,
                       difference_pp=x-y)
    return rows


def paired_effect(d):
    """Invert the exact, two-sided, equal-tailed signed-rank test at alpha=.05."""
    n = len(d)
    walsh = sorted((x+y)/2 for i, x in enumerate(d) for y in d[i:])
    assert len(set(walsh)) == len(walsh) and 0 not in walsh
    counts = [1]
    for rank in range(1, n+1):
        counts += [0]*rank
        for k in range(len(counts)-1, rank-1, -1):
            counts[k] += counts[k-rank]
    assert len(counts) == len(walsh)+1 and sum(counts) == 2**n
    # Reject at T <= c or T >= N-c. Walsh indices below are zero-based.
    c = max(k for k in range(len(counts)) if 40*sum(counts[:k+1]) <= 2**n)
    tail = sum(counts[:c+1]) / 2**n
    return dict(wins=sum(x > 0 for x in d), losses=sum(x < 0 for x in d),
                mean_pp=st.mean(d), median_pp=st.median(d), hl_pp=st.median(walsh),
                ci_low_pp=walsh[c], ci_high_pp=walsh[-1-c],
                nominal_coverage=0.95, attained_coverage=1-2*tail,
                tail_probability=tail, critical_c=c, walsh_count=len(walsh))


def bayesian(d, s):
    """Benavoli et al. (2017), Eq. 11. Reuse the same weights for both radii."""
    n = len(d)
    z = np.array([0.0] + d)
    pair = (z[:, None]+z[None, :])/2
    alpha = np.ones(n+1)
    alpha[0] = s
    rng = np.random.Generator(np.random.PCG64([SEED, n, int(2*s)]))
    # Exact second moments E[wi wj] of the Dirichlet weights.
    moments = (np.outer(alpha, alpha)+np.diag(alpha))/((s+n)*(s+n+1))
    masks, totals, sums = {}, {}, {}
    for r in RADII:
        assert not np.any(np.abs(pair) == r)
        masks[r] = np.array([pair > r, np.abs(pair) <= r, pair < -r], dtype=float)
        totals[r] = np.zeros(3, dtype=np.int64)
        sums[r] = np.zeros(3)
    for start in range(0, DRAWS, BLOCK):
        w = rng.dirichlet(alpha, size=min(BLOCK, DRAWS-start))
        for r in RADII:
            p, _, m = masks[r]
            pos = ((w @ p)*w).sum(axis=1)
            neg = ((w @ m)*w).sum(axis=1)
            theta = np.column_stack((pos, 1-pos-neg, neg))
            assert np.all((theta == theta.max(axis=1)[:,None]).sum(axis=1) == 1)
            totals[r] += np.bincount(theta.argmax(axis=1), minlength=3)
            sums[r] += theta.sum(axis=0)
    for r in RADII:
        mean = (moments*masks[r]).sum(axis=(1,2))
        freq = totals[r]/DRAWS
        assert abs(mean.sum()-1) < 1e-12 and totals[r].sum() == DRAWS
        assert np.max(np.abs(sums[r]/DRAWS-mean)) < 0.002
        row = dict(s=s, prior_location_pp=0, rope_radius_pp=r, draws=DRAWS, seed=SEED)
        for key, v in [('mean', mean), ('largest', freq), ('count', totals[r]),
                       ('mcse', np.sqrt(freq*(1-freq)/DRAWS))]:
            row.update({key+'_'+k:x for k, x in zip(('spgcf','rope','lsgnn'), v)})
        yield row


def run(root, dest):
    src = root / 'paper' / 'current'
    dest.mkdir(parents=True, exist_ok=True)
    panels = {p: json.loads((src/(p+'.json')).read_text(encoding='utf-8'))
              for p in ('primary12','common14')}
    graphs = panels['common14']['graphs']
    info = load_differences(src, graphs)
    estimates, posteriors = [], []
    for name, panel in panels.items():
        for accuracy in (False, True):
            selected = [g for g in panel['graphs'] if not accuracy or info[g]['metric']=='accuracy']
            d = [info[g]['difference_pp'] for g in selected]
            if not accuracy:
                np.testing.assert_allclose(d, panel['wilcoxon']['LSGNN']['delta_pp'], atol=2e-10, rtol=0)
            labels = dict(source_panel=name, metrics='accuracy' if accuracy else 'mixed', n=len(d))
            estimates.append(dict(**labels, **paired_effect(d)))
            for s in STRENGTHS:
                posteriors.extend(dict(**labels, **row) for row in bayesian(d, s))
    csv_out(dest/'graph_differences.csv', list(info.values()))
    csv_out(dest/'paired_effects.csv', estimates)
    csv_out(dest/'bayesian_signed_rank.csv', posteriors)


if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    default_root = next((p for p in (here, *here.parents)
                         if (p/'paper/current/folds.csv').is_file()), Path.cwd())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=default_root, help='Extracted data directory')
    parser.add_argument('--out', type=Path, default=here/'results')
    args = parser.parse_args()
    run(args.root, args.out)

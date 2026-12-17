"""Cross-dataset inference from matched runs. The graph is the unit of analysis."""
import argparse
import csv
import itertools
import json
import math
import statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SPGCF="SPGCF"
GRAPHS = ("cora", "citeseer", "pubmed", "chameleon", "squirrel", "actor", "cornell",
          "texas", "roman_empire", "minesweeper", "physics", "ogbn_arxiv", "hin_acm", "hin_dblp")
COMMON = ("MLP", "GCN", "GAT", "LSGNN")
PRIMARY = ("LSGNN", "Dir-GNN", "GPFN")

ENDPOINTS = ("validation", "test")
ALPHA = .05
def require(ok,detail):
    if not ok: raise ValueError(detail)

def n_runs(graph):
    return 5 if graph == "ogbn_arxiv" else 10


def metric(graph):
    return "roc_auc" if graph == "minesweeper" else "accuracy"


def holm(values):
    out = [None] * len(values)
    last = 0.0
    for i, index in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        last = min(1.0, max(last, (len(values) - i) * values[index]))
        out[index] = last
    return out


def signed_rank(delta):
    """Two-sided exact test, discarding zero pairs. Doubled midranks give integer DP."""
    from scipy.stats import rankdata
    keep = [d for d in delta if d != 0]
    ranks = [int(2 * x) for x in rankdata([abs(d) for d in keep], method="average")]
    positive = sum(rank for rank, d in zip(ranks, keep) if d > 0)
    total = sum(ranks)
    w2 = min(positive, total - positive)
    counts = [1] + [0] * total
    for rank in ranks:
        for i in range(total, rank - 1, -1):
            counts[i] += counts[i - rank]
    p = min(1., 2 * sum(counts[:w2 + 1]) / (2 ** len(keep)))
    return dict(delta_pp=delta, wins=sum(d > 0 for d in keep), ties=len(delta) - len(keep),
                losses=sum(d < 0 for d in keep), W=w2 / 2, n_nonzero=len(keep), p_raw=p)


def inference(scores, methods):
    """Each row is one graph and each column is one method, starting with SPGCF."""
    import numpy as np
    import scipy
    from scipy.stats import friedmanchisquare, rankdata, studentized_range
    matrix = np.asarray(scores, dtype=float)
    n, k = matrix.shape
    require(k == len(methods) and n >= 3 and k >= 3 and np.isfinite(matrix).all(), "bad panel")
    ranks = rankdata(-matrix, axis=1, method="average")
    means = ranks.mean(axis=0)
    if np.all(ranks == (k + 1) / 2):
        chi2, p = 0., 1.
    else:
        chi2, p = map(float, friedmanchisquare(*matrix.T))
    se = math.sqrt(k * (k + 1) / (6 * n))
    q = float(studentized_range.ppf(1 - ALPHA, k, np.inf)) / math.sqrt(2)
    cd = q * se
    pairs = []
    for i, j in itertools.combinations(range(k), 2):
        gap = abs(float(means[i] - means[j]))
        p_pair = float(studentized_range.sf(gap * math.sqrt(2) / se, k, np.inf))
        pairs.append(dict(methods=[methods[i], methods[j]], gap=gap, p_nemenyi=p_pair,
                          reject=p < ALPHA and gap > cd))
    tests = {}
    for j in range(1, k):
        delta = [round(float(x - y), 10) for x, y in zip(matrix[:, 0], matrix[:, j])]
        tests[methods[j]] = signed_rank(delta)
    for row, adj in zip(tests.values(), holm([t["p_raw"] for t in tests.values()])):
        row.update(p_holm=adj, marker="**" if adj < .01 else "*" if adj < .05 else "")
    return dict(n_graphs=n, methods=methods, scipy=scipy.__version__, ranks=ranks.tolist(),
                average_ranks=dict(zip(methods, means.tolist())),
                friedman=dict(chi2=chi2, df=k - 1, p=p, tie_corrected=True, alpha=ALPHA),
                nemenyi=dict(cd=cd, q=q, alpha=ALPHA, posthoc_enabled=p < ALPHA, pairs=pairs),
                wilcoxon=tests, wilcoxon_protocol="Exact two-sided signed ranks of SPGCF minus "
                "baseline graph means in percentage points, zero differences dropped, tied "
                "absolute differences receive midranks. Holm family = all SPGCF comparisons in "
                "this panel and endpoint. * adjusted p < .05, ** adjusted p < .01.")



def read_runs(local):
    if not local:
        with (ROOT/'reference/folds.csv').open(encoding='utf8', newline='') as f:
            for row in csv.DictReader(f):
                yield row['dataset'], row['method'], int(row['split']), int(row['seed']), row['mask_id'], (float(row['validation_pct']),float(row['test_pct']))
        return
    base = ROOT/'results'
    configs=json.loads((ROOT/'config/baselines.json').read_bytes())
    for g in GRAPHS:
        for i in range(n_runs(g)):
            path=base/'benchmark/SPGCF/results'/f'main__{g}__s{i:02d}.json'
            if not path.is_file(): continue
            m=json.loads(path.read_bytes())
            md=m['dataset_metadata']
            sizes=md['split_sizes'][i]
            def scores(v,t):
                return tuple(round(a*sizes[k]/100)*100/sizes[k] if metric(g)=='accuracy' else a
                             for a,k in [(v,'val'),(t,'test')])
            yield g,SPGCF,i,m['training']['seed'],md['split_sha256'],scores(m['validation']['score_percent'],m['final_test']['score_percent'])
            for method in configs:
                other=base/'baselines'/method/g/f'split{i:02d}.json'
                if not other.exists(): continue
                b=json.loads(other.read_bytes())
                yield g,method,i,b['seed'],b['split_sha256'],scores(b['val_score'],b['test_metric_pct'])

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--local',action='store_true',help='Use new runs instead of the archived split scores')
    local=ap.parse_args().local
    scores={}; masks={}; groups={}
    for g,m,i,seed,mask,y in read_runs(local):
        require(g in GRAPHS and 0<=i<n_runs(g) and seed==20261201+i,'Unmatched graph, fold or seed')
        require(mask==masks.setdefault((g,i),mask) and (g,m,i) not in scores,'Mask mismatch or duplicate split')
        scores[g,m,i]=y
    for g,m in sorted(set((g,m) for g,m,i in scores)):
        if any((g,m,i) not in scores for i in range(n_runs(g))):continue
        groups[g,m]=dict()
        for j,ep in enumerate(ENDPOINTS):
            xs=[scores[g,m,i][j] for i in range(n_runs(g))]
            groups[g,m][ep]=dict(n=len(xs),mean=round(statistics.fmean(xs),10),std=statistics.stdev(xs))
    panels={}
    for group,graphs,baselines in [('primary12',GRAPHS[:12],PRIMARY),('common14',GRAPHS,COMMON)]:
        methods=(SPGCF,*baselines)
        for ep in ENDPOINTS:
            values=[[groups[g,m][ep]['mean'] for m in methods] for g in graphs]
            inf=inference(values,methods)
            panels[f'{group}_{ep}']=inf
            print(group,ep,inf['average_ranks'],inf['friedman']['p'])
            if not local and ep=='test':
                ref=json.loads((ROOT/'plotting/work/figure_data.json').read_bytes())['cd'][group]
                require(inf['average_ranks']==ref['average_ranks'] and math.isclose(inf['nemenyi']['cd'],ref['nemenyi']['cd'],rel_tol=1e-8),'Figure 2 mismatch')
    results=ROOT/'results'
    results.mkdir(exist_ok=True)
    target=results/('local_comparison.json' if local else 'reference_comparison.json')
    target.write_text(json.dumps(dict(panels=panels,complete_groups=[dict(dataset=g,method=m,**row) for (g,m),row in groups.items()]),indent=2),encoding='utf8')
    print(len(scores),'folds,',len(groups),'complete groups')

if __name__=='__main__':
    main()


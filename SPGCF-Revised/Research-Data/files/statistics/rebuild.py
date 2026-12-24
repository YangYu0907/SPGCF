"""Rebuild supplementary Tables S31-S33 from the extracted research data. Python 3.11+, NumPy."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from statistics import mean
import csv
import itertools
from compare_lsgnn import run, paired_effect, csv_out

here = Path(__file__).resolve().parent
root = here.parent
dest = here/'results'
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def put(number, rows):
    with (dest/f'Table_S{number}.csv').open('w',encoding='utf-8',newline='') as f:
        csv.writer(f,lineterminator='\n').writerows(rows)
def fmt(x, signed=True):
    return format(float(x),'+.3f' if signed else '.3f').replace('-','−')
def rank_p(v):
    by_abs=sorted(v,key=abs)
    assert len(set(map(abs,v)))==len(v) and 0 not in v
    stat=sum(i for i,x in enumerate(by_abs,1) if x>0)
    sums=[0]
    for i in range(1,len(v)+1):
        sums += [j+i for j in sums]
    return min(1.,2*min(sum(t<=stat for t in sums),sum(t>=stat for t in sums))/len(sums))
def group(v):
    return [str(len(v)),fmt(mean(v)),str(sum(t>0 for t in v))]
def rebuild():
    run(root,dest)
    name={'hin_acm':'acm','hin_dblp':'dblp'}
    def index(k):return {x['Graph'].lower():x for x in read(root/f'paper/tables/Table_{k}.csv')}
    s2,s7=index('2'),index('B1')
    effects=read(root/'paper/figures/Fig3_paired_effects.csv')
    methods=['no_psgf','no_rfa']
    diffs={a:{name.get(x['dataset'],x['dataset']):float(x['mean']) for x in effects if x['ablation']==a}for a in methods}
    sets=list(diffs[methods[0]])
    assert len(sets)==12 and set(sets)==set(diffs[methods[1]])
    raw=[rank_p(list(diffs[m].values())) for m in methods]
    holm=[min(1.,2*x if x==min(raw) else max(x,2*min(raw)))for x in raw]
    assert [round(x,4)for x in holm]==[.3394,.1045]
    abls=[]
    for i,m in enumerate(methods):
        v=list(diffs[m].values())
        abls.append(dict(contrast=['No filter','No RFA'][i],n=len(v),p_raw=raw[i],p_holm=holm[i],**paired_effect(v)))
    csv_out(dest/'ablation_effects.csv',abls)
    s31=[['Comparator','Panel','Wins','Mean','Median','HL','95% interval']]
    for row in read(dest/'paired_effects.csv')+abls:
        n=str(row['n'])
        label=n+(' acc.' if row.get('metrics')=='accuracy' else ' all')
        s31.append([row.get('contrast','LSGNN'),label,str(row['wins']),fmt(row['mean_pp']),fmt(row['median_pp']),fmt(row['hl_pp']),
                    '['+fmt(row['ci_low_pp'],False)+', '+fmt(row['ci_high_pp'],False)+']'])
    put(31,s31)
    s32=[['Panel','Radius','S mean','E mean','L mean','S largest','E largest','L largest']]
    for row in read(dest/'bayesian_signed_rank.csv'):
        if float(row['s'])!=1:continue
        label=row['n']+(' acc.' if row['metrics']=='accuracy' else ' all')
        s32.append([label,row['rope_radius_pp']]+[format(float(row[k+'_'+tag])*100,'.1f')for k in ('mean','largest')for tag in ('spgcf','rope','lsgnn')])
    put(32,s32)
    routes={'GCN':'Directional','Mean':'Directional','Low-pass':'Low-pass','Multiscale':'Multiscale'}
    detail=[]
    for g in sets:
        detail.append(dict(graph=s2[g]['Graph'],direction=s2[g]['Dir.'],h_pct=s2[g]['h (%)'],route=routes[s7[g]['Encoder']],filter_pp=diffs['no_psgf'][g],rfa_pp=diffs['no_rfa'][g]))
    csv_out(dest/'ablation_groups.csv',detail)
    s33=[['Grouping','Subset','Graphs','Filter Δ','Positive','RFA Δ','Positive']]
    for kind,field,items in [('Encoder route','route',['Low-pass','Multiscale','Directional']),('Asymmetric input','direction',['Yes','No'])]:
        for item in items:
            sub=[t for t in detail if t[field]==item]
            a,b=(group([t[k] for t in sub])for k in ('filter_pp','rfa_pp'))
            s33.append([kind,item,*a,*b[1:]])
    put(33,s33)
    for t in detail:assert (t['direction']=='Yes')==(float(t['h_pct'])<50)
    depth=read(root/'paper/figures/Fig4_pairs.csv')
    result=[]
    for (g,k),block in itertools.groupby(sorted(depth,key=lambda x:(x['dataset'],int(x['K']))),key=lambda x:(x['dataset'],int(x['K']))):
        rows=list(block)
        v=[float(x['SPGCF'])-float(x['No RFA'])for x in rows]
        assert len(v)==10
        result.append(dict(graph=g,depth=k,mean_pp=mean(v),wins=sum(x>0 for x in v),n=len(v)))
    csv_out(dest/'depth_effects.csv',result)
    print('Rebuilt Tables S31-S33 and graph-level summaries.')
if __name__=='__main__':rebuild()

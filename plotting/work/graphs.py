"""Portable rendering of Figures 2-8 from the manuscript data snapshot.
Run python run.py in the package root for reproducibility checks.
"""
from pathlib import Path
import statistics as st, gc, argparse, json
W = Path(__file__).resolve().parent
F = W.parent / "output"
F.mkdir(exist_ok=True)
V = "SPGCF"
def cd_groups(ranks, cd):
    groups=[]
    for lo,x in enumerate(ranks):
        hi=max(i for i,v in enumerate(ranks) if v-x<=cd)
        if hi>lo and (not groups or hi>groups[-1][1]):
            groups.append((lo,hi))
    return groups
def j(p):
    return json.loads(p.read_bytes())
parser=argparse.ArgumentParser()
parser.add_argument('ids',type=int,nargs='*')
args=parser.parse_args()
ids=args.ids or list(range(2,9))
if any(i not in range(2,9) for i in ids):
    parser.error("expected figure numbers 2-8")
rows, data=j(W/'abl.json'),j(W/'figure_data.json')
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager, ticker
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory
from plotting_fonts import register
register()
navy='#172B45'; blue='#235D9E'; teal='#057C79'; amber='#BD5924'; magenta='#9E4777'; light='#DDE5EA'; muted='#435C71'; sea='#DDF1F0'
mpl.rcParams.update({'font.family':'Times New Roman','font.size':8.6,'text.color':navy,'mathtext.fontset':'stix',
                     'pdf.fonttype':42,'ps.fonttype':42,'figure.dpi':160,'figure.facecolor':'white','figure.autolayout':False,
                     'axes.titlesize':9.5,'axes.labelsize':8.6,'axes.labelcolor':navy,'axes.linewidth':.58,'axes.edgecolor':muted,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'axes.unicode_minus':True,
                     'xtick.color':navy,'ytick.color':navy,'xtick.labelsize':8,'ytick.labelsize':8,'xtick.direction':'out','ytick.direction':'out',
                     'xtick.major.size':2.4,'ytick.major.size':2.4,'xtick.major.width':.58,'ytick.major.width':.58,
                     'xtick.major.pad':2.3,'ytick.major.pad':2.3,'axes.labelpad':2.3,'legend.fontsize':8.2,
                     'legend.frameon':False,'lines.linewidth':1.2,'lines.markersize':4,'grid.linewidth':.5,'grid.color':light})
WIDTH=6.2
def canvas(height):
    return plt.figure(figsize=(WIDTH,height),dpi=160)
def panel(fig,x,y,w,h):
    H=fig.get_size_inches()[1]
    return fig.add_axes([x/WIDTH,y/H,w/WIDTH,h/H])
def label(fig,x,y,s,size=8.4,ha='left',color=navy,weight='normal',**kw):
    return fig.text(x/WIDTH,y/fig.get_size_inches()[1],s,ha=ha,va='center',fontsize=size,color=color,fontweight=weight,**kw)
def head(fig,x,y,s):
    return label(fig,x,y,s,9.5,weight='bold')
def graphkey(col,marker,style='-'):
    return Line2D([],[],label=None,color=col,ls=style,marker=marker,ms=4,lw=1.15)
def key(fig,x,y,handles,labels,gap=1.5):
    return fig.legend(handles,labels,loc='center',bbox_to_anchor=(x/WIDTH,y/fig.get_size_inches()[1]),ncols=len(labels),handlelength=1.75,handletextpad=.45,columnspacing=gap,borderaxespad=0)
def finish(fig,i):
    fig.canvas.draw()
    base=fig.bbox
    for t in fig.findobj(mpl.text.Text):
        if t.get_visible() and t.get_text().strip():
            b=t.get_window_extent()
            if min(b.width,b.height)>0 and (b.x0 < -1 or b.y0 < -1 or b.x1 > base.width+1 or b.y1>base.height+1):
                print('check label',i,repr(t.get_text()),b.bounds)
    fig.savefig(F/f'Fig{i}.pdf',metadata={'Title':f'SPGCF Figure {i}','Creator':'Matplotlib','CreationDate':None})
    fig.savefig(F/f'Fig{i}.png',dpi=600)
    print('Figure',i,'inches',tuple(fig.get_size_inches()),flush=True)
    plt.close(fig)
    del fig
    gc.collect()
def fig2():
    f=canvas(2.39)
    for i,(k,total,sub) in enumerate([('primary12',4,'(a)   Focused comparison, 12 graphs'),('common14',5,'(b)   Common comparison, 14 graphs')]):
        d=data['cd'][k]; cd=d['nemenyi']['cd']
        ranks=sorted(d['average_ranks'].items(),key=lambda t:t[1]); n=len(ranks)
        gr=cd_groups([v for m,v in ranks],cd)
        x=(.06,2.84)[i]
        head(f,x,2.267,sub)
        w=.454*(total-1+.32)
        a=panel(f,x+.69,.52,w,1.19)
        a.set(xlim=(.84,total+.16),ylim=(n-.5,-.5))
        a.set_xticks(range(1,total+1));a.xaxis.tick_top()
        a.set_yticks(range(n),[m  for m,v in ranks])
        a.tick_params('y',pad=4,length=0,labelsize=8.5);a.tick_params('x',labelsize=8.5)
        a.spines[['left','bottom']].set_visible(False);a.spines['top'].set_visible(True)
        a.grid(axis='x',ls=(0,(3,2)))
        for y,(m,v) in enumerate(ranks):
            c=amber if m==V else blue
            if m==V:
                a.axhspan(y-.4,y+.4,facecolor='#FEF1E6',zorder=-1)
                a.get_yticklabels()[0].set_color(amber);a.get_yticklabels()[0].set_weight('bold')
            a.plot([1,v],[y,y],color=c,alpha=.56,lw=1.05)
            a.plot(v,y,marker='D' if m==V else 'o',color=c,markersize=4.7 if m==V else 4)
            a.text(1+.35/w,y,f'{v:.3f}',transform=a.get_yaxis_transform(),ha='right',va='center',color=c,fontsize=8.6,fontweight='bold' if m==V else 'normal')
        for j,(first,last) in enumerate(gr):
            xx=1+(.45+j*.098)/w
            a.plot([xx,xx],[first,last],marker='o',ms=2.6,color=teal,linewidth=1.4,transform=a.get_yaxis_transform(),clip_on=False)
        t=a.get_xaxis_transform()
        a.plot([1,1+cd],[1.233]*2,marker='|',ms=5,color=teal,linewidth=1.25,transform=t,clip_on=False)
        a.text(1+cd+.12,1.233,f'CD = {cd:.3f}',transform=t,ha='left',va='center',fontsize=8.35,color=teal)
        label(f,x+.69+w/2,.322,'Mean rank   (1 = best)',8.4,ha='center')
    label(f,3.10,.105,'Vertical bars connect groups with no significant pairwise difference (Nemenyi, α = 0.05).',8.1,color=muted,ha='center')
    finish(f,2)
def fig3():
    by={}
    for r in rows:by.setdefault(r['dataset'],[]).append(r)
    order={'no_psgf':'No DB-PSGF','no_attention':'No attention','no_rfa':'No RFA','no_spcl':'No HC-SPCL','naive_spcl':'Naive SPCL','undirected':'Undirected'}
    lab={'cora':'Cora','chameleon':'Chameleon','citeseer':'CiteSeer','pubmed':'PubMed','roman_empire':'Roman-empire','ogbn_arxiv':'ogbn-arxiv','hin_acm':'ACM','hin_dblp':'DBLP'}
    colors=[blue,teal,magenta,amber,'#67539D','#367148']
    # Each row is one complete ten-split comparison, never a partial mean.
    if {k:len(group) for k,group in by.items()}!={'cora':5,'chameleon':6,'citeseer':5,'squirrel':6,'pubmed':5,'actor':6}:
        raise ValueError('Unexpected Figure 3 group count')
    # The within-graph Holm adjustment is post hoc. Stars do not refer to pooled BH.
    for family in by.values():
        previous=0.
        for i,record in enumerate(sorted(family,key=lambda x:x['p_raw'])):
            previous=min(1.,max(previous,(len(family)-i)*record['p_raw']))
            if not record['active'] or abs(record['p_holm']-previous)>1e-12:
                raise ValueError('Ineligible contrast or mismatched adjustment')
    for r in rows:
        z=[a-b for a,b in zip(r['full_scores'],r['variant_scores'],strict=True)]
        if not (len(z)==r['n']==10 and r['metric']=='accuracy' and r['holm_family_size']==len(by[r['dataset']])
                and abs(st.mean(z)-r['delta'])<1e-8 and abs(st.stdev(z)-r['delta_std'])<1e-8):
            raise ValueError('Mismatched split data')
    H=7.67; f=canvas(H)
    # Each row appears on the full linear scale. All intervals intersecting
    # the detail panel fit there in full. Arrows locate the remaining rows.
    wide=panel(f,1.79,.67,1.49,H-1.01)
    detail=panel(f,3.53,.67,1.51,H-1.01)
    for ax,lo,hi,ticks in [(wide,-5,40,list(range(-5,41,5))),(detail,-2,5,list(range(-2,6)))]:
        ax.set(xlim=(lo,hi),ylim=(len(rows)-.5,-.5))
        ax.patch.set_visible(False)
        ax.set_xticks(ticks);ax.set_yticks([]);ax.tick_params('x',labelsize=8.4)
        ax.spines['left'].set_visible(False)
        ax.grid(axis='x',ls=(0,(3,2)));ax.set_axisbelow('line')
        ax.axvline(0,c=navy,lw=.85,zorder=2)
    wide.xaxis.set_minor_locator(ticker.NullLocator())
    wide.tick_params('x',which='minor',length=1.65,width=.55)
    for x,s,ha in [(.04,'Graph','left'),(.85,'Variant','left'),(2.535,'Full range (pp)','center'),(4.285,'Detail (pp)','center'),(5.65,'Mean ± SD','center')]:
        label(f,x,H-.16,s,8.9,weight='bold',ha=ha)
    y=0
    trans=blended_transform_factory(f.transFigure,wide.transData)
    for gi,(g,rr) in enumerate(by.items()):
        col=colors[gi%len(colors)]
        if gi%2==1:
            wide.add_patch(Rectangle((.005,y-.5),.99,len(rr),facecolor='#F1F6F8',edgecolor='none',transform=trans,zorder=-5,clip_on=False))
        wide.plot([.006,.994],[y-.5]*2,lw=.6,c='#A4B9C8',transform=trans,clip_on=False)
        wide.text(.04/WIDTH,y+(len(rr)-1)/2,lab.get(g,g.title()),transform=trans,ha='left',va='center',fontsize=8.55,color=col,fontweight='bold')
        for r in rr:
            mark='*' if r['p_holm']<.05 else ''
            wide.text(.85/WIDTH,y,order[r['ablation']]+mark,va='center',fontsize=8.45,ha='left',transform=trans)
            mu,sd=r['delta'],r['delta_std']
            for ax,ms in [(wide,3.2),(detail,4.0)]:
                lo,hi=ax.get_xlim()
                if mu-sd>hi and ax is detail:
                    ax.annotate('',xy=(4.93,y),xytext=(3.70,y),arrowprops=dict(arrowstyle='-|>',color=col,lw=1,shrinkA=0,shrinkB=0,mutation_scale=8))
                else:
                    if mu-sd<lo or mu+sd>hi:raise ValueError('Partially hidden interval')
                    ax.errorbar(mu,y,xerr=sd,fmt='o',ms=ms,mec=col,mfc=col,capsize=2.05,capthick=.82,elinewidth=1.05,color=col,zorder=4)
            wide.text(6.14/WIDTH,y,f"{mu:+.2f} ± {sd:.2f}".replace('-','−'),transform=trans,va='center',ha='right',fontsize=8.45)
            y+=1
    label(f,3.1,.298,'Test accuracy, full minus variant (percentage points). Arrows indicate intervals above +5 pp.',8.45,ha='center')
    label(f,3.1,.105,'* P < 0.05 after post hoc Holm adjustment within each graph. Ten paired splits per contrast.',8.25,color=muted,ha='center')
    finish(f,3)
def fig4():
    h=2.56; f=canvas(h)
    items=[('validation_accuracy_pct','(a)   Validation accuracy','Accuracy (%)',(50,85),[50,55,60,65,70,75,80,85]),
           ('rw_normalized_energy','(b)   Output energy','Normalized energy',(.20,.45),[.2,.25,.3,.35,.4,.45]),
           ('zero_norm_rows','(c)   Final directed layer','Zero rows (count)',(0,2200),[0,500,1000,1500,2000])]
    for i,(metric,title,ylabel,lims,ts) in enumerate(items):
        x=[.04,2.08,4.13][i]
        head(f,x,h-.142,title)
        a=panel(f,x+[.397,.49,.545][i],.56,[1.49,1.44,1.425][i],1.62)
        a.set_ylim(*lims);a.set_xlim(4,68);a.tick_params(labelsize=8.5)
        if i==2:a.tick_params(axis='x',pad=3.8)
        a.set_xticks([8,16,32,64],['8','16','32','64']);a.set_yticks(ts);a.grid(axis='y')
        if i==2:a.spines['left'].set_bounds(0,2000)
        a.set_xlabel('Depth (layers)',fontsize=8.5);a.set_ylabel(ylabel,fontsize=8.5)
        for m,c,style,mk in [('no_rfa',amber,'--','s'),('full',blue,'-','o')]:
            rr=sorted([r for r in data['depth'] if r['ablation']==m],key=lambda r:r['K'])
            vv=[r[metric] if i==0 else r['metrics' if i==1 else 'last_directional_metrics'][metric] for r in rr]
            if [r['K'] for r in rr]!=[8,16,32,64]: raise ValueError('Depth mismatch')
            if i==2:
                # Exact zeros in both series use open squares and smaller filled circles.
                a.plot([8,16,32,64],vv,marker=mk,ls=style,mec=c,mfc='white' if m=='no_rfa' else c,ms=5.9 if m=='no_rfa' else 3.05,color=c,clip_on=False,zorder=4 if m=='full' else 3)
                if m=='full':
                    for u in [0,3]:
                        a.annotate(str(vv[u]),(rr[u]['K'],vv[u]),xytext=(4 if u==0 else -5,3),textcoords='offset points',va='bottom',ha='left' if u==0 else 'right',fontsize=8.3,color=c)
            else:
                a.plot([8,16,32,64],vv,marker=mk,ls=style,mec=c,mfc='white' if m=='no_rfa' else c,ms=4.15,color=c)
    key(f,3.1,.099,[graphkey(blue,'o'),Line2D([],[],marker='s',ls='--',mec=amber,mfc='white',color=amber)],['Full','Without RFA'])
    finish(f,4)


def annot(a,x,y,name,dx,dy,color=navy,bold=False,line=True):
    a.annotate(name,(x,y),xytext=(dx,dy),textcoords='offset points',ha='left' if dx>=0 else 'right',va='center',color=color,
        fontsize=8.3,fontweight='bold' if bold else 'normal',
        arrowprops=dict(arrowstyle='-',lw=.56,shrinkA=1.1,shrinkB=3.0,color=color,alpha=.72) if line else None)
def fig5():
    f=canvas(3.25)
    head(f,.045,3.115,'(a)   Cora accuracy and latency')
    head(f,3.31,3.115,'(b)   SPGCF memory use')
    a=panel(f,.405,.64,2.58,2.27)
    b=panel(f,3.56,.64,2.55,2.27)
    c=data['latency']
    a.set_xscale('log',base=10);a.set_xlim(1,1000);a.set_ylim(74,92)
    a.set_xticks([1,10,100,1000],['1','10','100','1,000'])
    a.set_yticks(list(range(74,93,2)))

    a.set_xlabel('Inference time (ms, log scale)');a.set_ylabel('Test accuracy (%)')
    a.grid(axis='y')
    p=[r for r in c if r['pareto']]
    a.plot([r['inference_ms'] for r in p],[r['accuracy'] for r in p],ls=(0,(3,1.6)),color=teal,linewidth=.9,zorder=1)
    named={'MLP':(7,2),'GCN':(-3,12),'GCNII':(-4,18),'SPGCF':(9,15),'PolyGCL':(-2,-16),'LINKX':(15,-8),'Dir-GNN':(-6,-9)}
    for r in sorted(c,key=lambda v:-v['size_MB']):
        x,y,m=r['inference_ms'],r['accuracy'],r['method']
        col=amber if m=='SPGCF' else teal if r['pareto'] else blue
        zorder=5 if m=='SPGCF' else 4 if r['pareto'] else 2
        a.scatter(x,y,s=44*r['size_MB'],color=col,alpha=.86 if zorder>2 else .42,edgecolors=col,lw=.65,zorder=zorder)
        if m in named: annot(a,x,y,m,*named[m],color=col,bold=m=='SPGCF',line=m not in ('MLP','LINKX','PolyGCL'))
    b.set_xscale('log',base=10);b.set_xlim(100,300000)
    b.set_ylim(0,5)
    b.set_yticks(range(6))
    b.set_xticks([100,1000,10000,100000],['100','1,000','10,000','100,000'])
    for ax in (a,b):
        ax.xaxis.set_minor_locator(ticker.LogLocator(base=10,subs=tuple(range(2,10))))
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.tick_params(labelsize=8.45)
        ax.tick_params(axis='x',which='minor',length=1.75,width=.47)
        ax.tick_params(axis='x',which='major',length=3.1,width=.7)
        ax.grid(axis='x',ls=(0,(3,2)))
    b.set_xlabel('Nodes (log scale)');b.set_ylabel('Peak private memory (GiB)')
    b.grid(axis='y')
    tags={'cora':('Cora',4,-10),'physics':('Physics',1,12),'hin_acm':('ACM',-21,-3),'roman_empire':('Roman-empire',-7,9),
        'ogbn_arxiv':('ogbn-arxiv',-6,1),'texas':('Texas, Cornell',7,1),'squirrel':('Squirrel',-6,14),'pubmed':('PubMed',5,-9)}
    mem=data['memory']
    for g,r in mem.items():
        yy=r['peaks_gib'];x=r['n'];y=st.mean(yy)
        b.scatter([x],[y],s=12,color=blue,zorder=3)
        b.errorbar(x,y,yerr=[[y-min(yy)],[max(yy)-y]],ecolor=navy,elinewidth=.85,capthick=.72,capsize=1.85,fmt='none',zorder=4)
        if g in tags:annot(b,x,y,*tags[g],color=navy,line=g not in ('physics','ogbn_arxiv','texas','pubmed'))
    key(f,1.69,.195,[Line2D([],[],c=teal,ls='--',marker='o',ms=3.5,lw=.88),
                      Line2D([],[],marker='o',ms=4.69,c=blue,alpha=.55,ls=''),
                      Line2D([],[],marker='o',ms=9.38,c=blue,alpha=.55,ls='')],['Pareto frontier','0.5 MB','2 MB'],gap=.7)
    label(f,4.73,.20,'Mean and range (Texas and Cornell overlap)',8.25,ha='center',color=muted)
    finish(f,5)


def fig6():
    c=j(W/'case.json')
    f=canvas(4.56)
    head(f,.045,4.419,'(a)   Power-series coefficients')
    head(f,3.04,4.419,'(b)   Attention by graph distance')
    a=panel(f,.505,2.55,2.315,1.645)
    b=panel(f,3.47,2.55,2.635,1.645)
    a.set_xlabel('Propagation order');a.set_ylabel('Weight (log₁₀ scale)')
    a.set_yscale('log',base=10);a.set_ylim(1e-4,1.0);a.set_xlim(-.35,10.35)
    a.set_yticks(10.0**np.arange(-4,1),[r'$10^{-4}$',r'$10^{-3}$',r'$10^{-2}$',r'$10^{-1}$',r'$10^{0}$'])
    a.yaxis.set_minor_locator(ticker.LogLocator(base=10,subs=(2,5)))
    a.yaxis.set_minor_formatter(ticker.NullFormatter());a.set_xticks(np.arange(11))
    a.grid(axis='y');b.grid(axis='y')
    b.set_xlabel('Undirected shortest path (hops)');b.set_ylabel('Attention mass (%)')
    b.set_xticks(range(6),['1','2','3','4','≥5','No path'])
    b.set_ylim(0,70);b.set_yticks(range(0,71,10));b.set_xlim(-.54,5.59)
    for i,(g,col,mk,ls) in enumerate([('citeseer',blue,'o','-'),('chameleon',amber,'s','--')]):
        r=c[g];p=np.array(r['power']);assert len(p)==11 and np.isclose(p.sum(),1) and min(p)>=1e-4
        assert r['bins']==['1','2','3','4','5+','inf']
        assert np.isclose(sum(r['mass']),1) and np.isclose(sum(r['pairs']),1)
        a.plot(range(len(p)),p,marker=mk,color=col,mfc='white' if i else col,ms=3.7,ls=ls)
        x=np.arange(6)+(i-.5)*.367
        b.bar(x,100*np.array(r['mass']),.325,color=col,alpha=.92,lw=0)
        b.plot(x,100*np.array(r['pairs']),marker='_',ms=7,lw=0,color=navy,clip_on=False,mew=1.3,zorder=3)
    key(f,3.12,2.035,[graphkey(blue,'o'),Line2D([],[],color=amber,marker='s',ms=4,mfc='white',ls='--'),Line2D([],[],marker='_',ls='',color=navy,ms=8,mew=1.4)],
        ['CiteSeer','Chameleon','Share of node pairs in (b)'],gap=1.7)
    head(f,.045,1.730,'(c)   An isolated CiteSeer query')
    head(f,3.04,1.730,'(d)   Probability of the predicted class')
    ex=c['citeseer']['example']
    panelc=panel(f,.04,.055,2.85,1.474);panelc.set_xlim(0,2.85);panelc.set_ylim(0,1.474);panelc.axis('off')
    nbrs=ex['key_neighbors']
    nodes=[ex['query'],ex['key']]+nbrs
    pos=[(.30,.808),(1.57,.808),(2.54,1.155),(2.54,.468)]
    for i in [2,3]:panelc.plot([pos[1][0],pos[i][0]],[pos[1][1],pos[i][1]],lw=1,c=muted)
    panelc.add_patch(FancyArrowPatch(pos[0],pos[1],arrowstyle='-|>',mutation_scale=9,ls=(0,(3,2)),lw=1.05,shrinkA=14,shrinkB=14,color=amber))
    for ix,(node,xy) in enumerate(zip(nodes,pos)):
        col=[blue,amber,teal,teal][ix]
        panelc.add_patch(Circle(xy,.179,edgecolor=col,lw=1,facecolor=['#EAF1FD','#FDEEE4','#DCF0EC','#DCF0EC'][ix],zorder=3))
        panelc.text(*xy,str(node),va='center',ha='center',fontsize=8.25,color=navy,fontweight='bold',zorder=4)
    for x,txt in ((.30,'Query'),(1.57,'Key')):panelc.text(x,1.14,txt,ha='center',va='center',fontsize=8.5)
    panelc.text(.93,.933,'Attends to',va='center',ha='center',color=amber,fontsize=8.2)
    panelc.text(.93,.536,'No graph path',va='center',ha='center',fontsize=8.2,color=muted)
    panelc.text(1.425,.130,f"Weight {ex['affinity']:.9f}    Uniform {ex['uniform']:.9f}",fontsize=8.1,ha='center',va='center')
    d=panel(f,3.91,.412,2.165,1.16)
    ys=np.arange(4);ps=np.array(ex['prob'])*100
    d.set_xlim(0,35);d.set_xticks(np.arange(0,36,5));d.set_yticks(ys,['Features','+ Attention','+ DB-PSGF','Fusion'])
    d.set_ylim(3.55,-.55);d.tick_params(axis='y',length=0,pad=4)
    d.grid(axis='x');d.spines['left'].set_visible(False)
    d.set_xlabel(f"Class {ex['predicted_class']} probability (%)")
    for i,p in enumerate(ps):
        col=[muted,blue,teal,amber][i]
        d.barh(i,p,height=.39,color=col)
        d.text(p+.65,i,f'{p:.2f}',va='center',ha='left',fontsize=8.2,color=col)
    finish(f,6)
def fig7():
    m=j(W/'embedding.json')
    cols=['#23629B','#DE7921','#008674','#A53D72','#74469E','#62A1C8','#968218']
    f=canvas(4.505)
    lim=75
    ticks=[-50,0,50]
    with np.load(W/'embedding.npz',allow_pickle=False) as em:
        for i,g in enumerate(('cora','chameleon')):
            y=em[g];jsort=np.random.default_rng(20261201).permutation(len(y))
            assert set(y)==set(range(7 if i==0 else 5))
            color=np.array(cols)[y]
            bottom=2.97-i*1.84
            side=1.212
            label(f,.090,bottom+.5*side,['Cora','Chameleon'][i],9.4,ha='center',rotation=90,weight='bold')
            for k,model in enumerate(('GCN','LSGNN','GPFN','SPGCF')):
                tag=f'{g}_{model}';pos=em[tag];s,d=m[tag]
                assert pos.shape==(len(y),2) and np.isfinite(pos).all() and np.abs(pos).max()<lim
                left=.47+1.487*k
                mid=left+.5*side
                if i==0: label(f,mid,4.37,model,9.6,color=teal if k==3 else navy,ha='center',weight='bold')
                a=panel(f,left,bottom,side,side)
                a.set(xlim=(-lim,lim),ylim=(-lim,lim),xticks=ticks,yticks=ticks)
                a.tick_params(axis='both',pad=1.45,length=2.1,labelsize=7.9)
                for spine in a.spines.values():spine.set(visible=True,color='#93A8B9',linewidth=.55)
                a.set_aspect('equal',adjustable='box')
                a.axvline(0,color=light,lw=.45,zorder=0)
                a.axhline(0,color=light,lw=.45,zorder=0)
                a.scatter(*pos[jsort].T,s=1.08,c=color[jsort],alpha=.77,linewidths=0,rasterized=False)
                label(f,mid,bottom-.265,f'S ↑ {s:.3f}   DBI ↓ {d:.2f}'.replace('-','−'),8.05,ha='center')
    label(f,3.18,.629,'Horizontal axis   t-SNE 1          Vertical axis   t-SNE 2',8.55,ha='center')
    key(f,3.1,.374,[Line2D([],[],marker='o',ms=5.2,color=col,ls='') for col in cols],
        [f'Class {i}' for i in range(7)],gap=.85)
    label(f,3.1,.120,'Class IDs are graph specific (Cora 0–6, Chameleon 0–4). S and DBI use the original embeddings.',8.2,color=muted,ha='center')
    finish(f,7)
def fig8():
    f=canvas(2.74)
    for i,g in enumerate(('hin_acm','hin_dblp')):
        t=data['relations'][g];wt=np.array(t['weights']); assert np.allclose(wt.sum(axis=-1),1.0)
        assert t['axes']==['global','local'] and wt.shape==(10,2,3)
        mean=wt.mean(axis=0);sd=wt.std(axis=0,ddof=1)
        assert (mean-sd).min()>=0 and (mean+sd).max()<=1
        x=.045+3.113*i;head(f,x,2.60,['(a)   ACM','(b)   DBLP'][i])
        a=panel(f,x+.45,.655,2.495,1.73)
        a.grid(axis='y');a.set_xlim(-.48,2.48);a.set_ylim(0,1)
        a.set_yticks([0,.25,.5,.75,1.],['0.00','0.25','0.50','0.75','1.00'])
        a.set_xticks(range(3),t['relations']);a.set_ylabel('Relation weight')
        for k,col in enumerate((blue,amber)):
            xs=np.arange(3)+(k-.5)*.415
            a.bar(xs,mean[k],width=.377,yerr=sd[k],color=col,alpha=.93,error_kw=dict(capsize=2.8,elinewidth=.83,capthick=.87,ecolor=navy))
            for j,u in enumerate(xs):
                yy=mean[k,j]+sd[k,j]+.028;cc=navy;va='bottom'
                if yy>.92: yy=mean[k,j]-sd[k,j]-.042;cc='white';va='top'
                a.text(u,yy,f'{mean[k,j]:.3f}',va=va,ha='center',fontsize=8.1,color=cc)
    key(f,3.1,.326,[Rectangle((0,0),1,1,fc=blue),Rectangle((0,0),1,1,fc=amber)],['Global view','Local view'])
    label(f,3.10,.102,'Error bars show ±1 sample SD across ten splits.',8.1,color=muted,ha='center')
    finish(f,8)



for i in ids:
    globals()[f'fig{i}']()
    gc.collect()

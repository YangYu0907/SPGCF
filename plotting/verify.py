"""Render with image input disabled and compare the graphics with the manuscript."""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import argparse, gc, json, os, runpy, sys, tempfile
parser=argparse.ArgumentParser()
parser.add_argument('manuscript',type=Path,help='Path to the clean Word document')
parser.add_argument('--font-dir',type=Path,default=Path(os.getenv('WINDIR','C:/Windows'))/'Fonts')
args=parser.parse_args()
root=Path(__file__).resolve().parent
inputs=json.loads((root/'inputs.json').read_bytes())
reference=json.loads((root/'reference.json').read_bytes())['figures']
for name,digest in inputs.items():
    assert sha256((root/name).read_bytes()).hexdigest()==digest,name
with ZipFile(args.manuscript) as archive:
    embedded={sha256(archive.read(f)).hexdigest():f for f in archive.namelist() if f.startswith('word/media/')}
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
os.environ.update(MPLBACKEND='Agg',SPGCF_FONT_DIR=str(args.font_dir.resolve()))
for key in ('MATPLOTLIBRC','SOURCE_DATE_EPOCH'):
    os.environ.pop(key,None)
tmp=tempfile.TemporaryDirectory(dir=root)
os.environ['MPLCONFIGDIR']=tmp.name
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.image import AxesImage,FigureImage,BboxImage
from matplotlib.offsetbox import OffsetImage
from PIL import Image
from matplotlib.text import Text
import numpy as np
results={}
def prohibited(*args,**kwargs):
    raise AssertionError('Input bitmap or raster image layer detected')
Image.open=prohibited
Axes.imshow=prohibited
Figure.figimage=prohibited
def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    name,mode,flags=args
    ext=Path(os.fsdecode(name)).suffix.lower()
    if ext in ('.png','.jpg','.jpeg','.bmp','.gif','.pdf','.svg','.tif','.tiff','.webp') and not ((flags & os.O_TRUNC) and Path(os.fsdecode(name)).resolve().parent==root/"output"):
        raise AssertionError('Loading a picture during rendering: '+str(name))
sys.addaudithook(guard)
original=Figure.savefig
def axis_review(figure,tag):
    """Check the actual tick labels, physical scaling and visible plot areas."""
    spans=[]
    for ax in figure.axes:
        if not ax.axison:
            spans.append({'type':'schematic'})
            continue
        d={}
        for dim,axis in enumerate((ax.xaxis,ax.yaxis)):
            name='xy'[dim]
            ticks=axis.get_majorticklocs()
            labels=axis.get_majorticklabels()
            use=[q for q in labels if q.get_visible() and q.get_text()]
            rects=[q.get_window_extent() for q in use]
            for i,u in enumerate(rects):
                assert not any(u.overlaps(v) for v in rects[i+1:]),(tag,name,"overlapping ticks")
                assert u.x0>=-1 and u.y0>=-1 and u.x1<=figure.bbox.width+1 and u.y1<=figure.bbox.height+1
            low,high=sorted(axis.get_view_interval())
            vals=np.array([x for x in ticks if low-1e-10<=x<=high+1e-10])
            coords=(ax.get_xaxis_transform() if dim==0 else ax.get_yaxis_transform())
            pairs=np.zeros((len(vals),2))
            pairs[:,dim]=vals
            pixels=coords.transform(pairs)[:,dim]
            if len(vals)>1:
                steps=np.diff(np.log10(vals) if axis.get_scale()=='log' else vals)
                ratio=np.abs(np.diff(pixels)/steps)/figure.dpi*72
                assert np.isfinite(ratio).all() and np.allclose(ratio,ratio[0],rtol=1e-7,atol=1e-7)
                d[name+'_pt_per_unit_or_decade']=float(ratio[0])
            d[name+'_labels']=[q.get_text() for q in use]
            d[name+'_spacing_pt']=[round(float(x),5) for x in np.abs(np.diff(pixels))/figure.dpi*72]
        spans.append(d)
    if tag=='Fig2':
        assert np.isclose(*[s['x_pt_per_unit_or_decade'] for s in spans])
    if tag=='Fig3':
        assert [list(ax.get_xlim()) for ax in figure.axes]==[[-5,40],[-2,5]]
        assert np.allclose(np.diff(figure.axes[0].get_xticks()),5)
        assert np.allclose(np.diff(figure.axes[1].get_xticks()),1)
    if tag=='Fig4':
        for ax in figure.axes:
            assert np.array_equal(ax.get_xticks(),[8,16,32,64]) and ax.get_xscale()=='linear'
    if tag=='Fig5':
        assert all(ax.get_xscale()=='log' and ax.get_yscale()=='linear' for ax in figure.axes)
    if tag=='Fig6':
        assert figure.axes[0].get_yscale()=='log'
        assert np.array_equal(figure.axes[-1].get_xticks(),np.arange(0,36,5))
    if tag=='Fig7':
        for ax,s in zip(figure.axes,spans):
            assert np.isclose(s['x_pt_per_unit_or_decade'],s['y_pt_per_unit_or_decade'])
            assert np.allclose(ax.get_xlim(),[-75,75]) and np.allclose(ax.get_ylim(),[-75,75])
    if tag=='Fig8':
        assert all(s['y_labels']==['0.00','0.25','0.50','0.75','1.00'] for s in spans)
    return spans

def monitored(self,path,*a,**kw):
    path=Path(path)
    assert not any(isinstance(obj,(AxesImage,FigureImage,BboxImage,OffsetImage)) for obj in self.findobj())
    rec=results.setdefault(path.stem,dict(axes=len(self.axes),image_layers=0,lines=sum(len(ax.lines) for ax in self.axes),collections=sum(len(ax.collections) for ax in self.axes),patches=sum(len(ax.patches) for ax in self.axes),text_objects=len(self.findobj(Text)),limits=[dict(x=list(map(float,ax.get_xlim())),y=list(map(float,ax.get_ylim())),xscale=ax.get_xscale(),yscale=ax.get_yscale(),xticks=ax.get_xticks().tolist(),yticks=ax.get_yticks().tolist()) for ax in self.axes]))
    assert rec['axes'] and rec['lines']+rec['collections']+rec['patches']
    if path.suffix=='.pdf':rec['display_checks']=axis_review(self,path.stem)
    return original(self,path,*a,**kw)
Figure.savefig=monitored
sys.path.insert(0,str(root/'work'))
sys.argv=['graphs.py']
runpy.run_path(str(root/'work'/'graphs.py'),run_name='__main__')
assert sorted(results)==[f'Fig{i}' for i in range(2,9)]
# A separate process reads the exported files only after all drawing has ended.
out=root/'output'
(out/'artists.json').write_text(json.dumps(results,indent=2),encoding='utf8')
import subprocess
validation="""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import json,sys
root=Path.cwd()
with ZipFile(sys.argv[1]) as archive:
    embedded={sha256(archive.read(f)).hexdigest():f for f in archive.namelist() if f.startswith('word/media/')}
results=json.loads((root/'output'/'artists.json').read_bytes())
ref=json.loads((root/'reference.json').read_bytes())['figures']
for tag,r in results.items():
    for ext in ('png','pdf'):
        digest=sha256((root/'output'/(tag+'.'+ext)).read_bytes()).hexdigest()
        r[ext+'_sha256']=digest
        r[ext+'_identical']=digest==ref[tag][ext]
    r['embedded']=embedded.get(r['png_sha256'])
    print(tag,'axes',r['axes'],'bitmap layers',r['image_layers'],'Word',r['embedded'],'PDF',r['pdf_identical'])
(root/'output'/'verification.json').write_text(json.dumps(results,indent=2),encoding='utf8')
assert all(r['embedded'] and r['pdf_identical'] and r['png_identical'] for r in results.values())
"""
subprocess.run([sys.executable,'-B','-c',validation,str(args.manuscript.resolve())],cwd=root,check=True)
tmp.cleanup()

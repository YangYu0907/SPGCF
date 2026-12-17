"""Draw and check Figures 2 to 8 from archived values. No training or internet is needed."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys, tempfile
from PIL import Image
ROOT=Path(__file__).resolve().parent
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def pixels(p):
    h=hashlib.sha256()
    with Image.open(p) as im:
        wi,he=im.size
        for y in range(0,he,100):
            h.update(im.crop((0,y,wi,min(he,y+100))).convert('RGBA').tobytes())
    return dict(width=wi,height=he,rgba=h.hexdigest())
def run():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--font-dir',type=Path,help='Folder containing the four Times New Roman files')
    args=ap.parse_args()
    ref=json.loads((ROOT/'reference.json').read_bytes())
    fonts=args.font_dir or (Path(os.environ['WINDIR'])/'Fonts' if 'WINDIR' in os.environ else None)
    if not fonts or not all((fonts/f).is_file() for f in ref['fonts']):
        ap.error('Use --font-dir to supply times.ttf, timesbd.ttf, timesi.ttf and timesbi.ttf')
    for name,sha in json.loads((ROOT/'inputs.json').read_bytes()).items():
        if digest(ROOT/name)!=sha:
            raise ValueError('Input changed: '+name)
    for name,sha in ref['fonts'].items():
        if digest(fonts/name)!=sha:
            print('Font file differs: '+name)
    env=os.environ.copy()
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
        env[k]='1'
    env.update(PYTHONHASHSEED='0',MPLBACKEND='Agg',SPGCF_FONT_DIR=str(fonts.resolve()))
    env.pop('MATPLOTLIBRC',None)
    env.pop('SOURCE_DATE_EPOCH',None)
    with tempfile.TemporaryDirectory(dir=ROOT) as cache:
        env['MPLCONFIGDIR']=cache
        subprocess.run([sys.executable,'-B','-X','utf8','work/graphs.py'],check=True,cwd=ROOT,env=env)
    checks={}
    for name,target in ref['figures'].items():
        png=ROOT/'output'/(name+'.png')
        pdf=ROOT/'output'/(name+'.pdf')
        got=dict(png=digest(png),pdf=digest(pdf),**pixels(png))
        ok={k:got[k]==v for k,v in target.items()}
        print(name,'PNG',ok['png'],'pixels',ok['rgba'],'PDF',ok['pdf'])
        checks[name]=dict(matches=ok,actual=got)
    (ROOT/'output'/'checks.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf8')
    return 0 if all(all(v['matches'].values()) for v in checks.values()) else 2
if __name__=='__main__':
    sys.exit(run())

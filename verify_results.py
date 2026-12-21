"""Compare all regenerated tables and structured results with archived values."""
from pathlib import Path
import csv, hashlib, json, math, sys
ROOT=Path(__file__).resolve().parent
def check(a,b,path):
    if type(a) in (dict,list) and type(a)==type(b):
        if isinstance(a,dict) and set(a)!=set(b) or len(a)!=len(b):
            raise ValueError(path+' structure differs')
        for i in (a if isinstance(a,dict) else range(len(a))):
            check(a[i],b[i],path+'/'+str(i))
        return
    if type(a)==type(b) and a==b:return
    if type(a)!=bool and type(b)!=bool and (path.split('/')[0].endswith('.csv') or (isinstance(a,(float,int)) and isinstance(b,(float,int)))):
        try:
            x,y=float(a),float(b)
            if math.isclose(x,y,rel_tol=(1e-7 if path.startswith('floor_model_validation.json/functional_form/') else 1e-8),abs_tol=1e-12) or math.isnan(x) and math.isnan(y):return
        except (ValueError,TypeError):pass
    raise ValueError(f'{path}: expected {str(a)[:90]}, got {str(b)[:90]}')
def read(p):
    with p.open(encoding='utf-8',newline='') as f:
        return json.load(f) if p.suffix=='.json' else list(csv.reader(f))
def compare(results):
    files=sorted((ROOT/'expected').glob('*.*'))
    if not files:raise ValueError('Reference files missing')
    errors=[]
    for f in files:
        try:check(read(f),read(results/f.name),f.name)
        except (OSError,ValueError) as e:errors.append(str(e))
    if errors:raise ValueError('\n'.join(errors))
    print('PASS',len(files),'reference files')
if __name__=='__main__':
    lines=(ROOT/'SHA256SUMS').read_text().splitlines()
    if not lines:raise ValueError('Empty manifest')
    for line in lines:
        digest,name=line.split('  ',1)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError('Checksum mismatch: '+name)
    print('PASS',len(lines),'protected files')
    if '--inputs' not in sys.argv:
        compare(ROOT/'results')
        for name in (ROOT/'figures.txt').read_text().splitlines():
            if not (ROOT/'figures'/name).read_bytes().startswith(b'\x89PNG\r\n\x1a\n'): raise ValueError(name)
        print('Figure files present')

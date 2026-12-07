"""Blind reference preparation and matched-frame accuracy evaluation (stdlib only)."""
import argparse, csv, io, json, math, statistics, zipfile, hashlib
from pathlib import Path, PurePosixPath

def rows(z,n): return list(csv.DictReader(io.StringIO(z.read(n).decode('utf-8-sig'))))
def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
def write(p, data, fields):
 with p.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(data)
def key(r): return Path(r['video']).stem,int(r['frame'])
def number(s):
 try:
  v=float(s); return v if math.isfinite(v) else None
 except (ValueError,TypeError): return None

def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument('mode',choices=['prepare','evaluate']); p.add_argument('reference',type=Path); p.add_argument('results',type=Path); p.add_argument('output',type=Path); a=p.parse_args()
 with zipfile.ZipFile(a.reference) as z, zipfile.ZipFile(a.results) as q:
  ref=rows(z,'manual_reference.csv'); predictions={}
  for n in q.namelist():
   if n.endswith('/comparison.csv'):
    for r in rows(q,n):
     k=(PurePosixPath(n).parent.name,int(r['frame']))
     if k in predictions: raise ValueError(f'Duplicate prediction {k}')
     predictions[k]=r
  if len({key(r) for r in ref})!=len(ref): raise ValueError('Duplicate reference keys')
  for r in ref:
   v=predictions[key(r)]
   if abs(float(v['time_s'])-float(r['time_s']))>0.001: raise ValueError('Timestamp mismatch')
  a.output.mkdir(parents=True,exist_ok=True); labels=a.output/'manual_reference.csv'; manifest=a.output/'manifest.json'
  identity={'reference_sha256':digest(a.reference),'results_sha256':digest(a.results),'frames':len(ref)}
  if a.mode=='prepare':
   if labels.exists() or manifest.exists(): raise FileExistsError('Use a new output directory; existing labels protected')
   for r in ref:
    n=r['image'].replace('\\','/'); path=PurePosixPath(n)
    if path.is_absolute() or '..' in path.parts: raise ValueError('Unsafe image path')
    dest=a.output.joinpath(*path.parts); dest.parent.mkdir(parents=True,exist_ok=True); dest.write_bytes(z.read(n)); r['image']=n
   write(labels,ref,list(ref[0])); manifest.write_text(json.dumps(identity,indent=2)); print(f'Prepared {len(ref)} blind frames: {labels}'); return
  if json.loads(manifest.read_text())!=identity: raise ValueError('Archive identity mismatch')
  with labels.open(encoding='utf-8-sig',newline='') as f: lab=list(csv.DictReader(f))
  if len(lab)!=len(ref) or {key(r) for r in lab}!={key(r) for r in ref}: raise ValueError('Reference rows changed')
  manual={}; excluded=[]
  for r in lab:
   k=key(r); h=number(r['manual_height_mm']); u=number(r['uncertainty_mm'])
   if h is None or u is None or u<0 or h<0 or k[1]==0:
    excluded.append({'video':k[0],'frame':k[1],'reason':'initial_zero_not_independent' if k[1]==0 else 'missing_or_invalid_reference'}); continue
   manual[k]=(h,u)
  methods=['legacy','onset_disabled','adaptive_mm']; detail=[]; metrics=[]
  for group in ['ALL']+sorted({k[0] for k in manual}):
   ks=[k for k in manual if group=='ALL' or k[0]==group]
   for m in methods:
    errors=[]
    for k in ks:
     h,u=manual[k]; pred=number(predictions[k][m]); e=None if pred is None else pred-h
     if e is not None: errors.append(e)
     if group=='ALL': detail.append(dict(video=k[0],frame=k[1],method=m,reference_mm=h,uncertainty_mm=u,prediction_mm=pred,error_mm=e))
    n=len(errors); metrics.append(dict(group=group,method=m,reference_count=len(ks),matched=n,coverage=n/len(ks) if ks else None,mae=statistics.mean(map(abs,errors)) if n else None,rmse=math.sqrt(statistics.mean(e*e for e in errors)) if n else None,bias=statistics.mean(errors) if n else None,max_abs=max(map(abs,errors)) if n else None,within_0_5=sum(abs(e)<=.5 for e in errors)/n if n else None))
  common=[k for k in manual if all(number(predictions[k][m]) is not None for m in methods)]
  for m in methods:
   es=[number(predictions[k][m])-manual[k][0] for k in common]; metrics.append(dict(group='COMMON_FRAMES',method=m,reference_count=len(common),matched=len(common),mae=statistics.mean(map(abs,es)) if es else None,rmse=math.sqrt(statistics.mean(e*e for e in es)) if es else None,bias=statistics.mean(es) if es else None))
  report={'status':'PARTIAL_REFERENCE' if len(manual)<len(ref)-sum(key(r)[1]==0 for r in ref) else 'REFERENCE_COMPLETE','labelled_nonzero_frames':len(manual),'excluded':excluded,'metrics':metrics,'note':'Coverage and errors are separate. Common-frame errors compare identical subsets. Reference uncertainty is recorded, not subtracted from errors.'}
  (a.output/'validation.json').write_text(json.dumps(report,indent=2,allow_nan=False)); write(a.output/'errors.csv',detail,['video','frame','method','reference_mm','uncertainty_mm','prediction_mm','error_mm']); print(json.dumps(report,indent=2))
if __name__=='__main__': main()

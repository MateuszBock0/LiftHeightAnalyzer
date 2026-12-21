import cv2, pathlib, subprocess, hashlib, sys, os
import json, csv, math, shutil

def tool_path(name):
 root=pathlib.Path(getattr(sys,"_MEIPASS",pathlib.Path(__file__).resolve().parent))
 for candidate in (root/"tools"/(name+".exe"),root/"tools"/name):
  if candidate.is_file(): return str(candidate)
 found=shutil.which(name)
 if not found: raise RuntimeError(f"Missing {name}; install or bundle it")
 return found

def count(p):
 return int(subprocess.check_output([tool_path('ffprobe'),'-v','error','-select_streams','v:0','-show_entries','stream=nb_frames','-of','csv=p=0',str(p)]).strip())
def export(video,rows,out,progress=lambda n:None,limit=None):
 src=pathlib.Path(video); dest=pathlib.Path(out); dest.mkdir(parents=True,exist_ok=True); seg=dest/'segments'; seg.mkdir(exist_ok=True)
 if not rows or [r['frame'] for r in rows]!=list(range(len(rows))): raise ValueError('Invalid frame sequence')
 for tool in ('ffmpeg','ffprobe'):
  tool_path(tool)
 h=hashlib.sha256()
 with src.open('rb') as f:
  for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
 h.update(json.dumps(rows,sort_keys=True,allow_nan=False).encode()); h.update(b'RC53-segment-v2'); key=h.hexdigest(); manifest=seg/'key'
 if manifest.exists() and manifest.read_text()!=key: raise RuntimeError('Checkpoint mismatch: choose a new output directory')
 cap=cv2.VideoCapture(str(src)); fps=cap.get(cv2.CAP_PROP_FPS); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
 if n!=len(rows) or not math.isfinite(fps) or fps<=0: raise ValueError('Video and CSV frame count or FPS mismatch')
 manifest.write_text(key)
 done=0
 for start in range(0,len(rows),300):
  end=min(start+300,len(rows)); paths=[seg/f'{mode}_{start:05}.mp4' for mode in ('annotated','simple')]
  if all(p.exists() and count(p)==end-start for p in paths):
   progress(end); continue
  if limit is not None and done>=limit:return False
  cap=cv2.VideoCapture(str(src)); cap.set(cv2.CAP_PROP_POS_FRAMES,start); assert int(cap.get(cv2.CAP_PROP_POS_FRAMES))==start
  tmp=[p.with_suffix('.tmp.mp4') for p in paths]; ws=[cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'mp4v'),fps,(540,960)) for p in tmp]
  try:
   assert all(w.isOpened() for w in ws)
   for i in range(start,end):
    ok,im=cap.read(); assert ok; im=cv2.resize(im,(540,960)); r=rows[i]; y=r['final_image_y']; rel=r['relative_px']; label='HOLD' if y is None else ('Relative: unavailable' if rel is None else f'Relative: {rel:+.1f} px')
    if y is not None:cv2.line(im,(0,round(y)),(539,round(y)),(0,255,0),2)
    cv2.putText(im,label,(15,40),0,.7,(255,255,255),2); ws[1].write(im)
    cv2.putText(im,f'Frame {i} | {r["final_status"]}',(15,75),0,.6,(255,255,255),2)
    for v,s in r['candidates'][:5]:cv2.line(im,(220,round(v+r['dy'])),(245,round(v+r['dy'])),(0,165,255),1)
    ws[0].write(im)
  finally:
   cap.release()
   for w in ws:w.release()
  for t,p in zip(tmp,paths):assert count(t)==end-start; os.replace(t,p)
  done+=1; progress(end)
 for mode in ('annotated','simple'):
  listing=seg/f'{mode}.txt'; listing.write_text(''.join(f"file '{p.name}'\n" for p in sorted(seg.glob(f'{mode}_[0-9]*.mp4')))); final=dest/f'{mode}.mp4'; temp=dest/f'{mode}.tmp.mp4'; subprocess.run([tool_path('ffmpeg'),'-v','error','-y','-f','concat','-safe','0','-i',str(listing),'-c','copy',str(temp)],check=True); assert count(temp)==len(rows); os.replace(temp,final)
 fields=list(dict.fromkeys(k for r in rows for k in r if k!='time_s'))+['time_s']
 with (dest/'results.tmp.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
  for r in rows:w.writerow(dict(r,candidates=json.dumps(r['candidates']),time_s=r['frame']/fps))
 os.replace(dest/'results.tmp.csv',dest/'results.csv')
 return True

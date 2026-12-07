import argparse, csv, json, zipfile, time
from pathlib import Path
import cv2

TIMES=(0,.1,.25,.5,.75,1,1.5,2,3,4,5,6,8,10,12,13,14,15,20,30,40,44.9)
NAMES=('Top1mI0001-2697.mp4','Top20sII0001-2697.mp4')
def main():
    p=argparse.ArgumentParser(); p.add_argument('test',type=Path); args=p.parse_args()
    root=args.test.resolve(); videos=[root/'Old'/'Experiment_01'/n for n in NAMES]
    for v in videos:
        if not v.is_file(): raise SystemExit(f'Missing video: {v}')
        c=cv2.VideoCapture(str(v)); ok=c.isOpened(); c.release()
        if not ok: raise SystemExit(f'Cannot open: {v}')
    out=root/'AFT_Results'/f'reference_{time.time_ns()}'; out.mkdir(parents=True)
    rows=[]; errors=[]
    for v in videos:
        c=cv2.VideoCapture(str(v)); fps=c.get(cv2.CAP_PROP_FPS); n=int(c.get(cv2.CAP_PROP_FRAME_COUNT))
        try:
            if fps<=0 or n<=0: raise RuntimeError(f'Invalid metadata: {v}')
            d=out/v.stem; d.mkdir()
            for t in TIMES:
                i=min(n-1,round(t*fps)); c.set(cv2.CAP_PROP_POS_FRAMES,i); ok,im=c.read()
                if not ok: errors.append(f'{v.name}: frame {i} unreadable'); continue
                actual=int(round(c.get(cv2.CAP_PROP_POS_FRAMES)))-1
                if actual!=i: errors.append(f'{v.name}: requested {i}, decoded {actual}'); continue
                f=d/f'frame_{i:04d}.png'
                if not cv2.imwrite(str(f),im): errors.append(f'Write failed: {f.name}'); continue
                rows.append([v.name,i,i/fps,str(f.relative_to(out)), '', '', ''])
        finally: c.release()
    with (out/'manual_reference.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['video','frame','time_s','image','manual_height_mm','uncertainty_mm','notes']); w.writerows(rows)
    (out/'summary.json').write_text(json.dumps({'exported':len(rows),'expected':len(TIMES)*len(videos),'errors':errors,'status':'COMPLETE' if not errors else 'PARTIAL'},indent=2))
    z=out.with_suffix('.zip')
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as a:
        for f in out.rglob('*'):
            if f.is_file(): a.write(f,f.relative_to(out))
    print(f'Exported {len(rows)} frames; errors: {len(errors)}'); print('UPLOAD:',z)
if __name__=='__main__': main()

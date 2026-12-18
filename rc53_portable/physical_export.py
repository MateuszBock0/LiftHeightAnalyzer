import csv,json,hashlib
from pathlib import Path
import cv2,numpy as np
from physical_mode import PhysicalDetector
from postprocess import validate_rows

def analyse(video, calibration, output, progress=lambda n:None):
    cfg=json.loads(Path(calibration).read_text()); expected=cfg.pop('video_sha256'); hasher=hashlib.sha256()
    with Path(video).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):hasher.update(chunk)
    digest=hasher.hexdigest()
    if digest!=expected: raise ValueError('Calibration does not match recording SHA256')
    d=PhysicalDetector(**cfg); out=Path(output); out.mkdir(parents=True,exist_ok=False)
    cap=cv2.VideoCapture(str(video)); fps=cap.get(cv2.CAP_PROP_FPS); total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); rows=[]; writer=None
    try:
        if fps<=0:raise ValueError('Invalid FPS')
        writer=cv2.VideoWriter(str(out/'diagnostic.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(540,960))
        if not writer.isOpened():raise RuntimeError('Cannot open diagnostic writer')
        while True:
            ok,img=cap.read()
            if not ok:break
            r=d.measure(img,len(rows)); r['time_s']=len(rows)/fps; rows.append(r)
            view=cv2.resize(img,(540,960)); zero=int(round(np.interp(0,d.a[::-1,1],d.a[::-1,0]))); boundary=int(round(np.interp(r['boundary_mm'],d.a[::-1,1],d.a[::-1,0])))
            for y,color in [(zero,(255,255,0)),(boundary,(0,165,255)),(r['image_y'],(0,255,0))]:
                if y is not None:cv2.line(view,(0,int(y)),(539,int(y)),color,2)
            cv2.putText(view,f"{r['status']} | {r['height_mm'] if r['height_mm'] is not None else 'HOLD'}",(10,30),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1); writer.write(view)
            if len(rows)%30==0:progress(len(rows))
        if not rows or (total>0 and len(rows)!=total):raise RuntimeError('Incomplete decode')
    finally:
        cap.release()
        if writer:writer.release()
    with (out/'results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    rows=validate_rows(rows)
    with (out/'results_validated.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/'qa.json').write_text(json.dumps(dict(frames=len(rows),video_sha256=digest,physical_zero_y=zero,units='mm',hold=sum(r['height_mm'] is None for r in rows),validation='provisional',postprocess_rejected=sum(r['status']=='INVALID_POST' for r in rows)),indent=2))
    return rows

"""Physical analysis; raw evidence, validated CSV and matching diagnostic video."""
import csv,json,hashlib
from pathlib import Path
import cv2,numpy as np
from physical_mode import PhysicalDetector
from postprocess import validate_rows


def _write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def _diagnostic(video,out,d,rows,fps,progress=lambda n:None):
    cap=cv2.VideoCapture(str(video))
    writer=None
    simple=None
    try:
        writer=cv2.VideoWriter(str(out/'diagnostic.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(540,960))
        if not writer.isOpened():
            raise RuntimeError('Cannot open diagnostic writer')
        simple=cv2.VideoWriter(str(out/'simple.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(540,960))
        if not simple.isOpened():
            raise RuntimeError('Cannot open simple writer')
        snapshots={}
        for k,index in enumerate(np.linspace(0,len(rows)-1,10,dtype=int),1):
            snapshots.setdefault(int(index),[]).append(k)
        snapshot_dir=out/'snapshots'
        snapshot_dir.mkdir()
        for r in rows:
            ok,img=cap.read()
            if not ok:
                raise RuntimeError('Incomplete diagnostic decode')
            view=cv2.resize(img,(540,960))
            clean=view.copy()
            if r['height_mm'] is not None and r['image_y'] is not None:
                cv2.line(clean,*d.height_guide(r['height_mm'],r['aligned_y'],r['dx'],r['dy']),(0,255,0),2)
            simple.write(clean)
            if r['dy'] is not None:
                dy=r['dy']; dx=r.get('dx',0)
                zero=int(round(np.interp(0,d.a[::-1,1],d.a[::-1,0])))+dy
                boundary=int(round(np.interp(r['boundary_mm'],d.a[::-1,1],d.a[::-1,0])))+dy
                cv2.line(view,*d.height_guide(0,zero-dy,dx,dy),(255,255,0),1)
                cv2.line(view,*d.height_guide(r['boundary_mm'],boundary-dy,dx,dy),(0,165,255),1)
                for p0,p1 in d.roi_edges(0,min(959,zero-dy),dx,dy):
                    cv2.line(view,p0,p1,(180,180,180),1)
                if r['image_y'] is not None:
                    cv2.line(view,*d.height_guide(r['height_mm'],r['aligned_y'],dx,dy),(0,255,0),2)
                elif r['status']=='INVALID_POST' and r['raw_image_y'] is not None:
                    cv2.line(view,*d.height_guide(r['raw_height_mm'],r['raw_image_y']-dy,dx,dy),(0,0,255),2)
            label=f"{r['height_mm']:.2f} mm" if r['height_mm'] is not None else "NO MEASUREMENT"
            cv2.rectangle(view,(0,0),(540,52),(0,0,0),-1)
            cv2.putText(view,f"Frame {r['frame']} | {r['time_s']:.3f} s | {r['status']}",(8,19),cv2.FONT_HERSHEY_SIMPLEX,.46,(255,255,255),1)
            cv2.putText(view,label,(8,41),cv2.FONT_HERSHEY_SIMPLEX,.56,(0,255,0) if r['height_mm'] is not None else (0,165,255),1)
            writer.write(view)
            for k in snapshots.get(r['frame'],[]):
                if not cv2.imwrite(str(snapshot_dir/f'snapshot_{k:02d}.png'),view):
                    raise RuntimeError('Cannot save diagnostic snapshot')
            if (r["frame"]+1)%30==0 or r["frame"]+1==len(rows):
                progress(r["frame"]+1)
        if cap.read()[0]:
            raise RuntimeError('Diagnostic frame count differs from analysis')
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if simple is not None:
            simple.release()


def analyse(video, calibration, output, progress=lambda n:None, export_progress=lambda n:None, experimental_recovery=True, recovery_progress=lambda n:None):
    cfg=json.loads(Path(calibration).read_text()); expected=cfg.pop('video_sha256')
    with Path(video).open('rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    if digest!=expected:
        raise ValueError('Calibration does not match recording SHA256')
    d=PhysicalDetector(**cfg); out=Path(output); out.mkdir(parents=True,exist_ok=False)
    cap=cv2.VideoCapture(str(video)); fps=cap.get(cv2.CAP_PROP_FPS); total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); raw=[]
    try:
        if fps<=0:
            raise ValueError('Invalid FPS')
        while True:
            ok,img=cap.read()
            if not ok:
                break
            r=d.measure(img,len(raw));r['time_s']=len(raw)/fps;raw.append(r)
            if len(raw)%30==0:
                progress(len(raw))
        if raw: progress(len(raw))
        if not raw or (total>0 and len(raw)!=total):
            raise RuntimeError('Incomplete decode')
    finally:
        cap.release()
    rows=validate_rows(raw)
    recovery=dict(enabled=bool(experimental_recovery),selected="brightness",attempted=False)
    if experimental_recovery:
        from measurement_qa import measurement_quality
        from recovery_selection import choose_chromatic
        t=np.array([r['time_s'] for r in rows],float)
        h=np.array([r['height_mm'] if r['height_mm'] is not None else np.nan for r in rows])
        q=measurement_quality(t,h)
        if set(q['qa_flags']) & {'ABRUPT_ADVANCE_REVIEW','LOW_COVERAGE'}:
            recovery['attempted']=True
            candidate_detector=PhysicalDetector(**cfg,candidate_mode="chromatic")
            alt=[]
            recovery_progress(0)
            cap=cv2.VideoCapture(str(video))
            try:
                for base in raw:
                    ok,img=cap.read()
                    if not ok:
                        raise RuntimeError("Incomplete chromatic recovery decode")
                    r=candidate_detector.measure(img,base['frame'])
                    r['time_s']=base['time_s'];alt.append(r)
                    if len(alt)%30==0 or len(alt)==len(raw):
                        recovery_progress(len(alt))
                if cap.read()[0]:
                    raise RuntimeError("Chromatic recovery frame count differs")
            finally:
                cap.release()
            alt_rows=validate_rows(alt)
            alt_h=np.array([r['height_mm'] if r['height_mm'] is not None else np.nan for r in alt_rows])
            selection=choose_chromatic(t,h,alt_h)
            recovery.update(selection)
            _write_csv(out/'results_brightness.csv',raw)
            _write_csv(out/'results_brightness_validated.csv',rows)
            _write_csv(out/'results_chromatic.csv',alt)
            _write_csv(out/'results_chromatic_validated.csv',alt_rows)
            if selection['use_chromatic']:
                d,raw,rows=candidate_detector,alt,alt_rows
                recovery['selected']='chromatic'
    _write_csv(out/'results.csv',raw)
    _write_csv(out/'results_validated.csv',rows)
    _diagnostic(video,out,d,rows,fps,export_progress)
    valid=[r for r in rows if r['height_mm'] is not None]
    gap=0; longest=0
    for r in rows:
        gap=gap+1 if r['height_mm'] is None else 0
        longest=max(longest,gap)
    qa=dict(frames=len(rows),fps=fps,video_sha256=digest,physical_zero_y=float(d.a[d.a[:,1]==0,0][0]),
            units='mm',roi_axis=d.roi_axis,roi_mode='inclined' if d.roi_axis else 'fixed_fallback_or_near_vertical',raw_measured=sum(r['height_mm'] is not None for r in raw),
            valid_measured=len(valid),hold=len(rows)-len(valid),
            postprocess_rejected=sum(r['status']=='INVALID_POST' for r in rows),
            geometry_hold=sum(r['status']=='GEOMETRY_HOLD' for r in rows),
            longest_missing_frames=longest,
            validation='provisional' if valid else 'NO_VALID_MEASUREMENTS',
            first_valid_frame=valid[0]['frame'] if valid else None,
            last_valid_frame=valid[-1]['frame'] if valid else None,
            final_height_mm=valid[-1]['height_mm'] if valid else None,
            monotonic=all(a['height_mm']<=b['height_mm'] for a,b in zip(valid,valid[1:])),
            postprocess_policy='isolated excursions then longest nondecreasing observed subsequence; no replacements',
            synthesized_measurements=0,recovery=recovery)
    (out/'qa.json').write_text(json.dumps(qa,indent=2),encoding='utf-8')
    return rows


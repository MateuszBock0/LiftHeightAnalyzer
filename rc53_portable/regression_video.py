"""Reproducible private-video regression. No experiment files are committed.

Run: python regression_video.py input.mp4 new_output_directory
Or:  python regression_video.py input.mp4 existing_output_directory --verify-only
"""
import argparse, ast, csv, hashlib, json, math
from pathlib import Path
import cv2
import numpy as np
from automatic_analysis import analyse_video


def verify_output(video, output):
    output=Path(output)
    cfg=json.loads((output/'calibration.json').read_text(encoding='utf-8'))
    qa=json.loads((output/'qa_report.json').read_text(encoding='utf-8'))
    with Path(video).open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==cfg['video_sha256']==qa['video_sha256']
    with (output/'results.csv').open(newline='',encoding='utf-8') as f:
        raw=list(csv.DictReader(f))
    with (output/'results_validated.csv').open(newline='',encoding='utf-8') as f:
        validated=list(csv.DictReader(f))
    assert len(raw)==len(validated)==qa['frames'] and raw
    assert raw[0]['height_mm']=='' and validated[0]['height_mm']==''
    anchors=np.asarray(cfg['anchors'],float)
    last=None
    observed=0
    for i,(r,v) in enumerate(zip(raw,validated)):
        assert int(r['frame'])==int(v['frame'])==i
        assert math.isclose(float(r['time_s']),i/qa['fps'],abs_tol=1e-9)
        assert v['raw_height_mm']==r['height_mm'] and v['raw_image_y']==r['image_y']
        if r['height_mm']:
            h=float(r['height_mm']); y=float(r['aligned_y'])
            assert h>=0 and h+1e-9>=float(r['boundary_mm'])
            assert y<=anchors[-1,0] and float(r['image_y'])==y+float(r['dy'])
            assert y in [float(c[0]) for c in ast.literal_eval(r['candidates'])]
            assert math.isclose(h,float(np.interp(y,anchors[:,0],anchors[:,1])),abs_tol=1e-9)
        if v['height_mm']:
            h=float(v['height_mm'])
            assert v['height_mm']==r['height_mm'] and v['image_y']==r['image_y']
            assert last is None or h>=last
            last=h; observed+=1
        else:
            assert v['image_y']==v['aligned_y']==''
    assert observed==qa['valid_measured'] and observed>0
    assert qa['synthesized_measurements']==0
    cap=cv2.VideoCapture(str(output/'diagnostic.mp4'))
    count=0
    try:
        assert abs(cap.get(cv2.CAP_PROP_FPS)-qa['fps'])<.01
        while True:
            ok,frame=cap.read()
            if not ok:break
            assert frame.shape[:2]==(960,540)
            count+=1
    finally:
        cap.release()
    assert count==len(raw)
    for name in ('trajectory.png','calibration_overlay.png'):
        assert cv2.imread(str(output/name)) is not None
    return dict(qa,verification='PASS',decoded_diagnostic_frames=count,
                no_values_outside_candidates=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    if not args.verify_only:
        analyse_video(args.video,args.output,lambda n:print(n,flush=True) if n%300==0 else None)
    report=verify_output(args.video,args.output)
    (args.output/'regression.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

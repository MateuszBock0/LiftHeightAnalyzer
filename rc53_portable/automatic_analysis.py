"""Single-input automatic optical calibration and physical analysis."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from physical_export import analyse

# Historical calibration references retained for unit compatibility; not selected by the automatic path.
PROFILES = {
    "ac364abf33369e2641816b55a77523e29429153893fb9c15e3971cec3e2cc229": [[889.99669186142,0],[833.4463171758234,5],[777.4525556354793,10],[722.9965253003957,15],[671.4426595614937,20],[620.2808562312792,25],[571.3078218957248,30],[523.6427977406058,35],[476.7115738620756,40],[430.6382928046681,45],[385.04641771351953,50],[339.8347979525578,55],[295.06950644723895,60],[250.245774033367,65],[205.29504886746616,70]],
    "91c41e6ec2148a033ba120b69f43c3f523db621898b65ef71930cf5385404b91": [[203.30623492629311,70],[248.56306976808978,65],[293.42693261266965,60],[338.82114142907676,55],[384.65917374456086,50],[430.8448282681508,45],[477.0423547065132,40],[524.6227293922083,35],[572.5016083175865,30],[622.9429055381408,25],[673.4838444019972,20],[725.9812762516827,15],[780.5236506176298,10],[837.0049622751469,5],[848.5441343090099,4],[860.5109825055652,3],[872.0021643876892,2],[883.5147513422993,1],[896.1767583937251,0]]
}

def resolve_calibration(video, diagnostic_dir=None):
    import traceback
    trace={"stage":"video_hash"}
    frame=None; digest=None
    try:
        with Path(video).open("rb") as f:
            digest=hashlib.file_digest(f,"sha256").hexdigest()
        from auto_calibration import calibrate
        trace["stage"]="calibration_frame_read"
        cap=cv2.VideoCapture(str(video))
        try: ok,frame=cap.read()
        finally: cap.release()
        if not ok: raise ValueError("Cannot read calibration frame")
        return dict(calibrate(frame,diagnostics=trace),video_sha256=digest)
    except Exception as error:
        if diagnostic_dir is not None:
            try:
                from failure_diagnostics import save_failure_diagnostics
                save_failure_diagnostics(video,diagnostic_dir,error,trace["stage"],
                                         trace,frame,digest,traceback.format_exc())
            except Exception as diagnostic_error:
                # The original calibration exception must remain visible.
                error.add_note("Failure diagnostics: "+str(diagnostic_error))
        raise

def analyse_video(video, output, progress=lambda n:None, export_progress=lambda n:None, experimental_recovery=True, recovery_progress=lambda n:None):
    import tempfile
    out=Path(output)
    cfg=resolve_calibration(video,out)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"calibration.json"
        path.write_text(json.dumps(cfg),encoding="utf-8")
        rows=analyse(video,path,out,progress,export_progress,experimental_recovery=experimental_recovery,recovery_progress=recovery_progress)
    (out/"calibration.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    qa=json.loads((out/"qa.json").read_text())
    qa["calibration_method"]="paired_major_and_terminal_minor_ticks"
    qa["automatic_new_recording_calibration"]=True
    qa["terminal_modes"]=cfg["ruler_evidence"]["terminal_modes"]
    qa["ruler_pair_mode"]=cfg["ruler_evidence"]["pair_mode"]
    qa["zero_validation"]="paired terminal ruler marks at expected 1 mm spacing; FLUID LEVEL identity follows the specified fixture, not OCR"
    (out/"qa_report.json").write_text(json.dumps(qa,indent=2),encoding="utf-8")
    from plot_style import plot_curves
    plot_curves(out/"trajectory.png",[(Path(video).stem,
        [r["time_s"] for r in rows],
        [np.nan if r["height_mm"] is None else r["height_mm"] for r in rows])])
    cap=cv2.VideoCapture(str(video))
    try: ok,frame=cap.read()
    finally: cap.release()
    if not ok: raise RuntimeError("Cannot read calibration frame")
    frame=cv2.resize(frame,(540,960))
    xl,xr=cfg["ruler_positions"]
    for (yl,h),(yr,_) in zip(cfg["ruler_evidence"]["left"],cfg["ruler_evidence"]["right"]):
        cv2.line(frame,(xl,round(yl)),(xr,round(yr)),(255,255,0) if h==0 else (0,180,255),1)
        cv2.putText(frame,str(int(h)),(xr+6,round(yr)),cv2.FONT_HERSHEY_SIMPLEX,.35,(255,255,255),1)
    from physical_mode import PhysicalDetector
    geometry=PhysicalDetector(**{k:v for k,v in cfg.items() if k != 'video_sha256'})
    for p0,p1 in geometry.roi_edges(0,geometry.zero):
        cv2.line(frame,p0,p1,(255,255,255),1)
    if not cv2.imwrite(str(out/"calibration_overlay.png"),frame):
        raise RuntimeError("Cannot save calibration overlay")
    return rows



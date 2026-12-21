"""Non-measurement evidence for failed recordings; never changes acceptance."""
import json
import math
from pathlib import Path
import cv2


def save_failure_diagnostics(video, work, error, stage, trace=None, frame=None,
                             digest=None, traceback_text=None):
    video=Path(video)
    folder=Path(work)/"failure_diagnostics"
    folder.mkdir(parents=True,exist_ok=True)
    trace=trace or {}
    report=dict(schema_version=1,measurement_valid=False,video=video.name,
                stage=stage,error=str(error),error_type=type(error).__name__,
                calibration_trace=trace,video_sha256=digest,traceback=traceback_text,
                opencv_version=cv2.__version__,frames=[],warnings=[])
    def save(name,im):
        if not cv2.imwrite(str(folder/name),im):
            raise OSError("Cannot write "+name)
    def finite(x):
        return float(x) if math.isfinite(x) else None
    cap=None
    try:
        report["file_size_bytes"]=video.stat().st_size
        cap=cv2.VideoCapture(str(video))
        report["capture_opened"]=bool(cap.isOpened())
        for key,prop in (("width",cv2.CAP_PROP_FRAME_WIDTH),("height",cv2.CAP_PROP_FRAME_HEIGHT),
                         ("fps",cv2.CAP_PROP_FPS),("frame_count",cv2.CAP_PROP_FRAME_COUNT)):
            report[key]=finite(cap.get(prop))
        if not cap.isOpened():
            report["warnings"].append("VideoCapture could not open recording")
        if frame is None:
            ok,frame=cap.read()
            if not ok: frame=None
        if frame is not None:
            normal=cv2.resize(frame,(540,960))
            save("reference_native.jpg",frame)
            save("reference_0000.png",normal)
            report["frames"].append(dict(file="reference_0000.png",frame_index=0))
            overlay=normal.copy()
            for key,color in (("copper_candidates",(0,180,255)),("left_strips",(255,180,0)),("right_strips",(255,180,0))):
                for a,b in trace.get(key,[]):
                    cv2.rectangle(overlay,(a,65),(b,925),color,1)
            for track in trace.get("tracks",{}).values():
                for col in track.get("major_columns",[]):
                    for y in col["peaks_y"]:
                        cv2.circle(overlay,(col["x"],y),1,(0,0,255),-1)
                if track.get("status")=="PASS":
                    for y in track["selected_ticks_y"]:
                        cv2.circle(overlay,(track["selected_x"],round(y)),3,(0,255,0),1)
            cv2.putText(overlay,"DEBUG ONLY - NOT A CALIBRATION",(8,22),
                        cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,255),1)
            save("calibration_debug.png",overlay)
        else:
            report["warnings"].append("Reference frame could not be decoded")
        n=int(report.get("frame_count") or 0)
        fps=report.get("fps") or 0
        for index in sorted({min(n-1,round(fps)),n//2}-{0,-1}):
            if index<=0 or index>=n: continue
            try:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES,index):
                    raise OSError("Seek failed")
                ok,im=cap.read()
                if not ok: raise OSError("Decode failed")
                actual=finite(cap.get(cv2.CAP_PROP_POS_FRAMES))
                name=f"sample_{index:06d}.png"
                save(name,cv2.resize(im,(540,960)))
                report["frames"].append(dict(file=name,requested_frame_index=index,
                                             reported_next_frame_index=actual))
            except Exception as exc:
                report["warnings"].append(f"Sample {index}: {exc}")
    except Exception as exc:
        report["warnings"].append(f"Diagnostic capture: {exc}")
    finally:
        if cap is not None: cap.release()
    target=folder/"error.json"
    target.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    return report

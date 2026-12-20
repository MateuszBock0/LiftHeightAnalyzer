import csv, json, math, queue, sys, threading, time, hashlib
from pathlib import Path
import cv2
from RelativeFront import Detector, CONFIG
from integrated_review import integrate
from segment_export import export as export_segmented


def analyse(video, profile, progress=lambda n: None):
    cap = cv2.VideoCapture(str(video))
    rows = []
    try:
        ok, image = cap.read()
        if not ok:
            raise ValueError("Cannot read video")
        detector = Detector(image, *CONFIG[profile])
        while ok:
            rows.append(detector.measure(image, len(rows), True))
            progress(len(rows))
            ok, image = cap.read()
    finally:
        cap.release()
    return rows


def write_qa_report(video, profile, rows, out):
    import hashlib
    digest = hashlib.sha256()
    with Path(video).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    statuses = {}
    for row in rows:
        key = row["final_status"]
        statuses[key] = statuses.get(key, 0) + 1
    reference = next((r["final_y"] for r in rows if r["frame"] == 60), None)
    report = {
        "recording": Path(video).name,
        "input_sha256": digest.hexdigest(),
        "profile": profile,
        "profile_status": "IMAGE_SIGNATURE_MATCH_PROVISIONAL",
        "frames": len(rows),
        "status_counts": statuses,
        "reference_frame": 60,
        "reference_y_px": reference,
        "relative_displacement_available": reference is not None,
        "physical_zero": "NOT_ESTABLISHED",
        "monotonicity_enforced": False,
        "manual_review_required": sum(r["final_status"] in ("HOLD", "HOLD_REVIEW", "HOLD_USER") for r in rows),
        "review_decisions": sum(r["final_status"] == "REVIEW_ACCEPTED" for r in rows),
        "limitations": [
            "Relative pixel displacement only; no physical scale or zero is established.",
            "Geometry profile is selected from empirical image signatures.",
            "Candidate acceptance is a visual review decision, not independent scientific validation."
        ]
    }
    (Path(out) / "qa_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def gui():
    from legacy_gui import gui as run_gui
    run_gui()


def self_test():
    from integrated_review import integrate
    rows = [
        {"frame": 0, "aligned_y": None, "image_y": None, "dy": 0.0, "score": 0.0, "status": "HOLD", "candidates": []},
        {"frame": 1, "aligned_y": 100.0, "image_y": 100.0, "dy": 0.0, "score": 2.0, "status": "CANDIDATE", "candidates": [(100.0, 2.0)]},
        {"frame": 2, "aligned_y": 110.0, "image_y": 110.0, "dy": 0.0, "score": 2.0, "status": "CANDIDATE", "candidates": [(110.0, 2.0), (105.0, 1.0)]},
        {"frame": 3, "aligned_y": 99.0, "image_y": 99.0, "dy": 0.0, "score": 2.0, "status": "CANDIDATE", "candidates": [(99.0, 2.0)]},
    ]
    reviewed = integrate(rows, {2: 105.0}, reference=1)
    assert reviewed[0]["final_status"] == "HOLD"
    assert reviewed[2]["final_y"] == 105.0
    assert reviewed[2]["final_status"] == "REVIEW_ACCEPTED"
    assert reviewed[1]["relative_px"] == 0.0
    try:
        integrate(rows, {2: 104.0}, reference=1)
    except ValueError:
        pass
    else:
        raise AssertionError("Non-candidate decision was accepted")
    # Exercise physical-path imports and the actual optical candidate math
    # inside the packaged application (algorithm fixture, not measurement data).
    import numpy as np
    from automatic_analysis import resolve_calibration
    from auto_calibration import calibrate
    from physical_mode import PhysicalDetector
    from ruler_stabilization import RulerStabilizer
    from postprocess import validate_rows
    d=PhysicalDetector([(200,70),(900,0)],search=(210,901),background=(40,100))
    base=np.full((960,4),120.)
    assert not d.candidates(base)
    wet=base.copy()
    wet[770:900]-=10
    assert any(abs(c.y-770)<=3 and c.optical for c in d.candidates(wet))
    checked=validate_rows([{"height_mm":1.0,"status":"TRACKING"},{"height_mm":0.5,"status":"TRACKING"}])
    assert checked[1]["height_mm"] is None
    print("RC53_SELF_TEST_PASS")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    elif "--gui-self-test" in sys.argv:
        from legacy_gui import gui_self_test
        gui_self_test()
    else:
        gui()


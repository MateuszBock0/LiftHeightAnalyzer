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
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    import os
    from integrated_review import integrate
    from review_gui import ReviewDialog

    root = tk.Tk()
    root.title("LiftHeightAnalyzer RC5.3")
    root.geometry("650x440")
    events = queue.Queue()
    state = {"video": None, "profile": None, "rows": None, "output": None}

    status = tk.StringVar(value="Select an experimental recording to begin.")
    detail = tk.StringVar(value="Automatic measurement → exports → QA report")
    ttk.Label(root, text="LiftHeightAnalyzer RC5.3", font=("Segoe UI", 19, "bold")).pack(pady=(24, 8))
    ttk.Label(root, textvariable=status, wraplength=590, justify="center").pack(pady=8)
    ttk.Label(root, textvariable=detail, wraplength=590, justify="center").pack(pady=4)
    progress = ttk.Progressbar(root, mode="indeterminate", length=520)
    progress.pack(pady=14)

    def start_analysis():
        video = filedialog.askopenfilename(filetypes=[("Video recordings", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")])
        if not video:
            return
        state.update(video=Path(video), rows=None, output=None)
        choose.configure(state="disabled")
        physical_choose.configure(state="disabled")
        progress.start(12)
        status.set("Analysing frames and generating image candidates…")
        detail.set(str(video))

        def worker():
            try:
                from GeometryAuto import identify
                profile = identify(video, CONFIG)
                rows = analyse(video, profile, lambda n: events.put(("progress", f"Analysed {n} frames")))
                events.put(("analysis_done", (profile, rows)))
            except Exception as error:
                events.put(("error", str(error)))
        threading.Thread(target=worker, daemon=True).start()

    def begin_export(profile, rows):
        try:
            reviewed = integrate(rows, state.pop("decisions", {}))
        except Exception as error:
            progress.stop()
            choose.configure(state="normal"); physical_choose.configure(state="normal")
            messagebox.showerror("Review integration error", str(error))
            return
        state["rows"] = reviewed
        video = state["video"]
        output = video.parent / (video.stem + "_RC53_" + str(time.time_ns()))
        state["output"] = output
        status.set("Exporting CSV, annotated videos and QA report…")
        detail.set("HOLD frames remain explicitly unresolved.")
        progress.start(12)

        def worker():
            try:
                complete = export_segmented(video, reviewed, output,
                    lambda n: events.put(("progress", f"Exported {n} frames")))
                if not complete:
                    raise RuntimeError("Segment export did not complete.")
                write_qa_report(video, profile, reviewed, output)
                fps_cap = cv2.VideoCapture(str(video))
                fps = fps_cap.get(cv2.CAP_PROP_FPS)
                fps_cap.release()
                import matplotlib
                matplotlib.use("Agg")
                from matplotlib import pyplot as plt
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.plot([r["frame"] / fps for r in reviewed],
                        [float("nan") if r["relative_px"] is None else r["relative_px"] for r in reviewed])
                ax.set(xlabel="Time [s]", ylabel="Relative displacement [px at 540 × 960]",
                       title="Capillary front displacement — physical zero unverified")
                ax.grid(True, alpha=.3)
                fig.tight_layout()
                fig.savefig(output / "trajectory.png", dpi=180)
                plt.close(fig)
                events.put(("export_done", output))
            except Exception as error:
                events.put(("error", str(error)))

        threading.Thread(target=worker, daemon=True).start()

    def open_review(profile, rows):
        progress.stop()
        state["profile"] = profile
        state["rows"] = rows
        status.set(f"Analysis complete: {len(rows)} frames. Visual review is required.")
        detail.set(f"Detected geometry: {profile} (provisional image-signature match)")
        ReviewDialog(root, state["video"], rows,
                     lambda decisions: (state.update(decisions=decisions), begin_export(profile, rows)))

    def start_physical():
        video = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv")])
        if not video:
            return
        output = Path(video).parent / (Path(video).stem + "_physical_" + str(time.time_ns()))
        choose.configure(state="disabled")
        physical_choose.configure(state="disabled")
        progress.start(12)
        status.set("Physical measurement in progress")
        def worker():
            try:
                from automatic_analysis import analyse_video
                rows=analyse_video(video, output, lambda n: events.put(("progress", f"Physical: {n} frames")))
                if not any(r["height_mm"] is not None for r in rows):
                    raise RuntimeError(f"No valid measurements. Diagnostic files saved to: {output}")
                events.put(("export_done", output))
            except Exception as error:
                events.put(("error", str(error)))
        threading.Thread(target=worker, daemon=True).start()

    def poll():
        while not events.empty():
            kind, value = events.get()
            if kind == "progress":
                status.set(value)
            elif kind == "analysis_done":
                open_review(*value)
            elif kind == "export_done":
                progress.stop()
                choose.configure(state="normal"); physical_choose.configure(state="normal")
                output = value
                status.set("Processing and export completed.")
                detail.set(str(output))
                messagebox.showinfo("RC5.3 complete", f"Results saved to:\n{output}")
            elif kind == "error":
                progress.stop()
                choose.configure(state="normal"); physical_choose.configure(state="normal")
                status.set("Processing stopped.")
                messagebox.showerror("RC5.3 error", value)
        root.after(100, poll)

    choose = ttk.Button(root, text="Legacy Mode — relative pixels", command=start_analysis)
    # Legacy mode retained for development only.
    physical_choose = ttk.Button(root, text="Analyse video", command=start_physical)
    physical_choose.pack(pady=8)
    ttk.Label(root, text="Automatic optical calibration for the two-ruler copper fixture.",
              wraplength=590, justify="center").pack(pady=10)
    root.after(100, poll)
    root.mainloop()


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
    else:
        gui()


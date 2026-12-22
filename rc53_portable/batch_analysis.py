"""Batch adapter for the unchanged RC5.3 physical measurement engine."""
import csv
import os
import json
import time
import zipfile
import traceback
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np
from automatic_analysis import analyse_video
from plot_style import plot_curves as plot
from measurement_qa import measurement_quality
from publication_figures import publication_plot, write_guide


def videos(folder):
    return sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower()==".mp4"
                   and "ignore" not in p.name.lower()), key=lambda p:p.name.lower())


def experiment_groups(root):
    """Treat every directory with direct recordings as its own experiment."""
    root=Path(root)
    groups=[]
    for current,dirs,_ in os.walk(root,followlinks=False):
        dirs[:]=sorted((d for d in dirs if not d.casefold().startswith("_analysis")
                        and not (Path(current)/d).is_symlink()),key=str.casefold)
        folder=Path(current)
        found=videos(folder)
        if found:
            groups.append((folder,found))
    return groups


def average_runs(runs):
    """Complete-case average of a fixed cohort on the common time base.

    Partial observations remain counted, but mean/std are missing unless every
    run has a finite value at that time. No temporal interpolation.
    """
    length=min(len(t) for _,t,_ in runs)
    times=runs[0][1][:length]
    if not all(np.allclose(t[:length],times,rtol=0,atol=1e-6) for _,t,_ in runs):
        return None
    data=np.array([h[:length] for _,_,h in runs])
    valid=np.isfinite(data)
    count=valid.sum(axis=0)
    mean=np.full(length,np.nan)
    std=np.full(length,np.nan)
    keep=count==len(runs)
    mean[keep]=np.mean(data[:,keep],axis=0)
    std[keep]=np.std(data[:,keep],axis=0)
    return times,mean,std,count


def run_batch_analysis(root,log_callback=None,progress_callback=None):
    root=Path(root).resolve()
    emit=log_callback or (lambda message:None)
    progress=progress_callback or (lambda payload:None)
    groups=experiment_groups(root)
    total=sum(len(files) for _,files in groups)
    if not total:
        raise ValueError("No eligible MP4 recordings found in this folder or its experiment subfolders.")
    out=root/f"_analysis_v2_{time.time_ns()}"
    out.mkdir()
    log_path=out/"analysis.log"
    log_index=0
    def log(message):
        nonlocal log_index
        log_index+=1
        line=f"[{log_index:04d}] [{datetime.now().astimezone().isoformat(timespec='seconds')}] {message}"
        with log_path.open("a",encoding="utf-8") as f:
            f.write(line+"\n")
        emit(line)
    reports=[]; averages=[]; aggregations=[]; index=0
    figures=out/"Figures"
    write_guide(figures)
    figure_errors=[]
    figure_jobs=[]
    log("STEP 1/5 — Discovering recordings")
    # Reserve the nested output tree before creating recording folders.
    # This avoids collisions when a recording and a child directory share a stem.
    destinations={}
    for folder,_ in groups:
        if folder!=root:
            rel=folder.relative_to(root)
            dest=out/rel if rel.parts[0].casefold()!="figures" else out/"_input_groups"/rel
            dest.mkdir(parents=True,exist_ok=True)
            destinations[folder]=dest
    if any(folder==root for folder,_ in groups):
        dest=out/"_root_recordings"
        while dest.exists():
            dest=dest.with_name(dest.name+"_")
        dest.mkdir()
        destinations[root]=dest
    log(f"Discovered {total} recordings in {len(groups)} experiment folder(s).")
    log("STEP 2/5 — Calibration, measurement, QA and group aggregation")
    for folder,files in groups:
        dest=destinations[folder]
        group_name=folder.relative_to(root).as_posix() if folder!=root else "_root_recordings"

        runs=[]
        for video in files:
            index+=1
            work=dest/video.stem
            while work.exists():
                work=work.with_name(work.name+"_recording")
            last_phase=None
            def update(percent,phase,stage="live"):
                nonlocal last_phase
                if phase!=last_phase:
                    log(f"Recording {index}/{total} — {phase}: {group_name}/{video.name}")
                    last_phase=phase
                progress(dict(stage=stage,percent=percent,video_index=index,total_videos=total,
                              folder_name=group_name,video_name=video.name,phase=phase))
            report=dict(video=str(video),output=str(work.relative_to(out)))
            log(f"Starting recording {index}/{total}: {group_name}/{video.name}"); update(0,"Calibrating", "video_start")
            try:
                cap=cv2.VideoCapture(str(video))
                try: n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                finally: cap.release()
                rows=analyse_video(video,work,lambda k:update(5+40*min(k/max(1,n),1),"Measuring frames"),
                                   export_progress=lambda k:update(65+30*min(k/max(1,n),1),"Rendering diagnostic video"),
                                   recovery_progress=lambda k:update(45+20*min(k/max(1,n),1),"Chromatic recovery"))
                t=np.array([r["time_s"] for r in rows],dtype=float)
                h=np.array([np.nan if r["height_mm"] is None else r["height_mm"] for r in rows],dtype=float)
                valid=int(np.isfinite(h).sum())
                quality=measurement_quality(t,h)
                report.update(quality)
                qa_file=work/"qa_report.json"
                if qa_file.is_file():
                    recovery=json.loads(qa_file.read_text(encoding="utf-8")).get("recovery",{})
                    report["recovery"]=recovery
                    if recovery.get("attempted"):
                        log(f"Recovery {video.name}: {recovery['selected']} selected; "+(", ".join(recovery.get("reasons",[])) or "quality checks passed"))
                if not valid:
                    raise ValueError("No valid measurements; diagnostic files retained")
                runs.append((video.name,t,h))
                figure_jobs.append((figures/"recordings"/group_name/work.name/"trajectory",[(video.stem,t,h)],None))
                report.update(status="COMPLETE_UNVALIDATED",frames=len(rows),valid=valid)
                log(f"{video.name}: {valid}/{len(rows)} accepted measurements")
                if quality["qa_flags"]:
                    log(f"QA REVIEW {video.name}: {', '.join(quality['qa_flags'])}; "
                        f"longest missing interval {quality['longest_missing_seconds']:.2f} s")
            except Exception as error:
                report.update(status="ERROR",error=str(error))
                original_traceback=traceback.format_exc()
                log(f"{video.name}: ERROR — {error}")
                try:
                    path=work/"failure_diagnostics"/"error.json"
                    if path.is_file():
                        evidence=json.loads(path.read_text(encoding="utf-8"))
                    else:
                        from failure_diagnostics import save_failure_diagnostics
                        evidence=save_failure_diagnostics(video,work,error,"analysis_or_export",
                                                         traceback_text=original_traceback)
                    report["failure_stage"]=evidence["stage"]
                    report["diagnostics"]=path.relative_to(out).as_posix()
                    tracks=evidence.get("calibration_trace",{}).get("tracks",{})
                    reasons={side:t["reason"] for side,t in tracks.items() if "reason" in t}
                    report["failure_reasons"]=reasons
                    log(f"  Stage: {evidence['stage']}; "+("; ".join(f"{side}: {reason}" for side,reason in reasons.items()) or "see error.json"))
                except Exception as diagnostic_error:
                    report["diagnostics_error"]=str(diagnostic_error)
                    log(f"  Could not save failure diagnostics: {diagnostic_error}")
            reports.append(report)
            update(100, report["status"],"video_done" if report["status"]=="COMPLETE_UNVALIDATED" else "video_failed")
        log(f"Group aggregation: {group_name}")
        aggregation=dict(folder=group_name,expected_runs=len(files),successful_runs=len(runs))
        if runs:
            plot(dest/(folder.name+"_comparison.png"),runs)
            figure_jobs.append((figures/"groups"/group_name/"comparison",[(Path(n).stem,t,h) for n,t,h in runs],None))
        if len(runs)!=len(files):
            aggregation["status"]="HOLD_FAILED_RECORDINGS"
            log(f"{group_name}: aggregation HOLD — one or more recordings failed")
        else:
            avg=average_runs(runs)
            if avg is None:
                aggregation["status"]="HOLD_INCOMPATIBLE_TIMEBASE"
                log(f"{group_name}: aggregation HOLD — mismatched time bases")
            else:
                t,m,s,c=avg
                complete=np.isfinite(m)
                aggregation.update(status="COMPLETE_CASE" if complete.any() else "HOLD_NO_COMMON_OBSERVATIONS",
                                   common_frames=len(t),complete_frames=int(complete.sum()))
                with (dest/(folder.name+"_average.csv")).open("w",newline="",encoding="utf-8") as f:
                    writer=csv.writer(f)
                    writer.writerow(["time_s","mean_final_actual_height_mm","std_final_actual_height_mm","number_of_actual_measurements","number_of_videos_total"])
                    for i in range(len(t)):
                        writer.writerow([t[i],m[i] if complete[i] else "",s[i] if complete[i] else "",c[i],len(runs)])
                if complete.any():
                    plot(dest/(folder.name+"_average.png"),[(group_name,t,m)],average=True)
                    averages.append((group_name,t,m))
                    figure_jobs.append((figures/"groups"/group_name/"average",[(group_name,t,m)],None))
                    if len(runs)>1:
                        figure_jobs.append((figures/"groups"/group_name/"average_with_SD",[(group_name,t,m)],s))
                else:
                    log(f"{group_name}: aggregation HOLD — no common valid observations")
        aggregations.append(aggregation)
    log("STEP 3/5 — Consolidated comparison")
    if averages:
        plot(out/"all_folder_averages.png",averages,average=True)
        figure_jobs.append((figures/"all_folder_averages",averages,None))
    log("STEP 4/5 — Exporting publication figures")
    for j,(path,curves,spread) in enumerate(figure_jobs,1):
        try:
            log(f"Figure {j}/{len(figure_jobs)} — {path.relative_to(out).as_posix()}")
            progress(dict(stage="archive",percent=100*j/max(1,len(figure_jobs)),phase=f"Publication figures: {j}/{len(figure_jobs)}"))
            publication_plot(path,curves,spread=spread)
        except Exception as error:
            figure_errors.append(dict(path=path.relative_to(out).as_posix(),error=str(error)))
            log(f"FIGURE ERROR: {error}")
    failed=sum(r["status"]!="COMPLETE_UNVALIDATED" for r in reports)
    failure_archive=out.with_name(out.name+"_failures.zip") if failed else None
    (out/"summary.json").write_text(json.dumps(dict(version="2.0 RC5.3.11",publication_figures=dict(folder="Figures",formats=["png","pdf","svg"],gap_policy="solid_visual_connections",errors=figure_errors),log_file="analysis.log",failure_archive=failure_archive.name if failure_archive else None,validation="provisional",failed=failed,qa_review=sum(bool(r.get("qa_flags")) for r in reports if r["status"]!="ERROR"),discovered_recordings=total,videos=reports,aggregations=aggregations,average_policy="complete_case_fixed_cohort",plot_max_points=80,average_plot_gap_policy="max_original_gap_threshold_or_one_marker_interval",recovery_policy="quality_first_whole_recording_chromatic_fallback"),indent=2),encoding="utf-8")
    if failure_archive:
        with zipfile.ZipFile(failure_archive,"w",zipfile.ZIP_DEFLATED) as z:
            z.write(out/"summary.json","summary.json")
            for r in reports:
                if r["status"]=="ERROR":
                    for p in sorted((out/r["output"]/"failure_diagnostics").rglob("*")):
                        if p.is_file(): z.write(p,p.relative_to(out))
        log(f"Failure diagnostics ZIP: {failure_archive}")
    archive=out.with_suffix(".zip")
    log(f"STEP 5/5 — Packaging results: {archive}")
    members=sorted(p for p in out.rglob("*") if p.is_file() and p!=log_path)
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for i,p in enumerate(members,1):
            z.write(p,p.relative_to(out))
            progress(dict(stage="archive",percent=100*i/max(1,len(members)),phase=f"Packaging ZIP: {i}/{len(members)} files"))
        log(f"FINISHED — {total-failed}/{total} recordings processed; {len(figure_errors)} figure export errors")
        log(f"Results ZIP: {archive}")
        z.write(log_path,log_path.relative_to(out))
    progress(dict(stage="all_done",percent=100,video_index=total,total_videos=total))
    return out



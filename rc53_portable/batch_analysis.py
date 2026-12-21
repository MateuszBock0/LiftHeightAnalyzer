"""Batch adapter for the unchanged RC5.3 physical measurement engine."""
import csv
import json
import time
import zipfile
from pathlib import Path
import cv2
import numpy as np
from automatic_analysis import analyse_video
from plot_style import plot_curves as plot


def videos(folder):
    return sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower()==".mp4"
                   and "ignore" not in p.name.lower()), key=lambda p:p.name.lower())


def experiment_groups(root):
    root=Path(root)
    groups=[]
    direct=videos(root)
    if direct:
        groups.append((root,direct))
    for folder in sorted(root.iterdir(),key=lambda p:p.name.lower()):
        if folder.is_dir() and not folder.name.lower().startswith("_analysis"):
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
    log=log_callback or (lambda message:None)
    progress=progress_callback or (lambda payload:None)
    groups=experiment_groups(root)
    total=sum(len(files) for _,files in groups)
    if not total:
        raise ValueError("No eligible MP4 recordings found in this folder or its experiment subfolders.")
    out=root/f"_analysis_v2_{time.time_ns()}"
    out.mkdir()
    reports=[]; averages=[]; aggregations=[]; index=0
    for folder,files in groups:
        dest=out/"_root_recordings" if folder==root else out/folder.name
        dest.mkdir(exist_ok=True)
        runs=[]
        for video in files:
            index+=1
            work=dest/video.stem
            if work.exists():
                work=dest/(video.stem+"_"+str(index))
            def update(percent,phase,stage="live"):
                progress(dict(stage=stage,percent=percent,video_index=index,total_videos=total,
                              folder_name=folder.name,video_name=video.name,phase=phase))
            report=dict(video=str(video),output=str(work.relative_to(out)))
            log(f"Starting {video.name}"); update(0,"Calibrating", "video_start")
            try:
                cap=cv2.VideoCapture(str(video))
                try: n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                finally: cap.release()
                rows=analyse_video(video,work,lambda k:update(5+60*min(k/max(1,n),1),"Measuring frames"),
                                   export_progress=lambda k:update(65+30*min(k/max(1,n),1),"Rendering diagnostic video"))
                t=np.array([r["time_s"] for r in rows],dtype=float)
                h=np.array([np.nan if r["height_mm"] is None else r["height_mm"] for r in rows],dtype=float)
                valid=int(np.isfinite(h).sum())
                if not valid:
                    raise ValueError("No valid measurements; diagnostic files retained")
                runs.append((video.name,t,h))
                report.update(status="COMPLETE_UNVALIDATED",frames=len(rows),valid=valid)
                log(f"{video.name}: {valid}/{len(rows)} accepted measurements")
            except Exception as error:
                report.update(status="ERROR",error=str(error))
                log(f"{video.name}: ERROR — {error}")
            reports.append(report)
            update(100, report["status"],"video_done" if report["status"]=="COMPLETE_UNVALIDATED" else "video_failed")
        aggregation=dict(folder=folder.name,expected_runs=len(files),successful_runs=len(runs))
        if runs:
            plot(dest/(folder.name+"_comparison.png"),runs)
        if len(runs)!=len(files):
            aggregation["status"]="HOLD_FAILED_RECORDINGS"
            log(f"{folder.name}: aggregation HOLD — one or more recordings failed")
        else:
            avg=average_runs(runs)
            if avg is None:
                aggregation["status"]="HOLD_INCOMPATIBLE_TIMEBASE"
                log(f"{folder.name}: aggregation HOLD — mismatched time bases")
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
                    plot(dest/(folder.name+"_average.png"),[(folder.name,t,m)])
                    averages.append((folder.name,t,m))
                else:
                    log(f"{folder.name}: aggregation HOLD — no common valid observations")
        aggregations.append(aggregation)
    if averages:
        plot(out/"all_folder_averages.png",averages)
    failed=sum(r["status"]!="COMPLETE_UNVALIDATED" for r in reports)
    (out/"summary.json").write_text(json.dumps(dict(version="2.0 RC5.3.2",validation="provisional",failed=failed,videos=reports,aggregations=aggregations,average_policy="complete_case_fixed_cohort",plot_max_points=80),indent=2),encoding="utf-8")
    archive=out.with_suffix(".zip")
    members=sorted(p for p in out.rglob("*") if p.is_file())
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for i,p in enumerate(members,1):
            z.write(p,p.relative_to(out))
            progress(dict(stage="archive",percent=100*i/max(1,len(members)),phase=f"Packaging ZIP: {i}/{len(members)} files"))
    log(f"Results ZIP: {archive}")
    progress(dict(stage="all_done",percent=100,video_index=total,total_videos=total))
    return out


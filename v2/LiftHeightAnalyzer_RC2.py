"""RC2 integration candidate. Keep RC1 and original source beside this file."""
import argparse, csv, json, time, zipfile, shutil
from pathlib import Path
import numpy as np
import LiftHeightAnalyzer_v2 as E

ENGINE='895bef4d70c6f222b769263d541119773a9bd935643df7042ebcd3e59eb5d06b'
SOURCE='acf3da61ce000532e5cdd056c197bdd5e3c793497bcd55aadf85124947c7000f'
FIELDS='frame time_s front_y_raw_px front_y_validated_px front_y_bottom_up_px front_y_smoothed_px front_y_tracking_anchor_px front_y_final_measured_px height_raw_mm height_validated_mm height_bottom_up_mm height_smoothed_mm height_tracking_anchor_mm height_final_measured_mm height_final_measured_pre_spike_filter_mm transient_spike_rejected final_measurement_source wetting_detected validation_mode early_onset_mode early_onset_selected wetting_step_L wetting_score bottom_up_score bottom_connected_fraction bottom_seed_fraction bottom_longest_gap_mm front_candidate_count tracking_anchor nearest_ruler_mm confidence_score_raw detection_confidence_percent validated_confidence_score_raw validated_detection_confidence_percent raw_wetting_step_L raw_wetting_score raw_wetting_valid raw_relative_valid raw_bottom_connected tracking_type'.split()

def convert(src,dst):
    with src.open(newline='') as f: rows=list(csv.DictReader(f))
    with dst.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader()
        for r in rows:
            h=r['height_final_measured_mm']; pre=r['adaptive_mm']; y=r['front_y_final_measured_px']
            w.writerow(dict(frame=r['frame'],time_s=r['time_s'],front_y_final_measured_px=y,height_final_measured_mm=h,height_final_measured_pre_spike_filter_mm=pre,transient_spike_rejected=int(r['status']=='isolated_excursion'),final_measurement_source='adaptive_rc1' if h else 'unresolved',validation_mode=r['status'],tracking_type='adaptive_rc1'))
    return dict(time_s=np.array([float(r['time_s']) for r in rows]),height_final_measured_mm=np.array([float(r['height_final_measured_mm']) if r['height_final_measured_mm'] else np.nan for r in rows]),video_name=src.stem.removesuffix('_data'),video_path=str(src))

def run(root,log_callback=None,progress_callback=None,annotate=True):
    import LiftHeightAnalyzer as A
    if E.sha(Path(E.__file__))!=ENGINE or E.sha(Path(A.__file__))!=SOURCE: raise RuntimeError('Frozen source hash mismatch; use the tested RC1 and original source.')
    root=Path(root).resolve(); folders=A.find_experiment_folders(root)
    out=root/f'_analysis_v2_rc2_{time.time_ns()}'; out.mkdir(); reports=[]; averages={}; total=sum(len(A.find_videos_in_folder(f)) for f in folders); index=0
    if not total: raise RuntimeError('No eligible videos found')
    for folder in folders:
        dest=out/folder.name; dest.mkdir(); runs=[]
        for video in A.find_videos_in_folder(folder):
            index+=1; work=dest/video.stem; work.mkdir()
            A.emit_progress(progress_callback,stage='video_start',video_index=index,total_videos=total,folder_name=folder.name,video_name=video.name,percent=0.)
            try:
                report=E.measure(video,work,A,annotate)
                if report['status']=='COMPLETE_UNVALIDATED':
                    src=work/(video.stem+'_data.csv'); result=convert(src,dest/src.name); result['video_name']=video.name; runs.append(result)
                    for suffix in ('_plot.png','_marked.mp4'):
                        p=work/(video.stem+suffix)
                        if p.exists(): shutil.copy2(p,dest/p.name)
            except Exception as e: report={'status':'ERROR','error':repr(e)}
            report['video']=str(video); E.dump(work/'report.json',report); reports.append(report)
            A.emit_log(log_callback,f"{video.name}: {report['status']} — independent validation pending")
            A.emit_progress(progress_callback,stage='video_done' if report['status']=='COMPLETE_UNVALIDATED' else 'video_failed',video_index=index,total_videos=total,folder_name=folder.name,video_name=video.name,percent=100.)
        if runs:
            # Preserve frame-index aggregation only for matching time bases.
            ref=runs[0]['time_s']; compatible=all(np.allclose(ref[:min(len(ref),len(r['time_s']))],r['time_s'][:min(len(ref),len(r['time_s']))],rtol=0,atol=1e-6) for r in runs)
            if compatible:
                avg=A.calculate_folder_average(runs); averages[folder.name]=avg; A.save_folder_average_csv(dest/f'{folder.name}_average.csv',avg)
                E.plt.figure(); E.plt.plot(avg['time_s'],avg['mean_mm']); E.plt.fill_between(avg['time_s'],avg['mean_mm']-avg['std_mm'],avg['mean_mm']+avg['std_mm'],alpha=.2); E.plt.xlabel('Time (s)'); E.plt.ylabel('Capillary rise (mm)'); E.plt.savefig(dest/f'{folder.name}_average.png'); E.plt.close()
            else: A.emit_log(log_callback,f'{folder.name}: aggregation HOLD — mismatched time bases')
    if averages: A.save_all_folder_averages_plot(out/'all_folder_averages.png',root.name,averages)
    E.dump(out/'summary.json',dict(version='2.0 RC2',status='NOT_VALIDATED',videos=reports))
    archive=out.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob('*'):
            if p.is_file(): z.write(p,p.relative_to(out))
    A.emit_log(log_callback,f'UPLOAD: {archive}'); A.emit_progress(progress_callback,stage='all_done',percent=100.,video_index=total,total_videos=total)
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument('root',nargs='?',type=Path); p.add_argument('--no-video',action='store_true'); a=p.parse_args()
    if a.root: run(a.root,print,annotate=not a.no_video)
    else:
        import LiftHeightAnalyzer as A
        A.run_batch_analysis=run
        A.main()
if __name__=='__main__': main()

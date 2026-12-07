"""Final release candidate: frozen measurement engine, automatic visual outputs."""
import argparse, time, zipfile, shutil
from pathlib import Path
import numpy as np
from LiftHeightAnalyzer_RC2 import E, ENGINE, SOURCE, convert
import FinalVisuals as V

def run(root,log_callback=None,progress_callback=None,annotate=True):
    import LiftHeightAnalyzer as A
    if E.sha(Path(E.__file__))!=ENGINE or E.sha(Path(A.__file__))!=SOURCE: raise RuntimeError('Frozen source hash mismatch; use the tested RC1 and original source.')
    root=Path(root).resolve(); folders=[f for f in A.find_experiment_folders(root) if not f.name.startswith('_analysis') and A.find_videos_in_folder(f)]
    out=root/f'_analysis_v2_{time.time_ns()}'; out.mkdir(); reports=[]; averages={}; total=sum(len(A.find_videos_in_folder(f)) for f in folders); index=0
    if not total: raise RuntimeError('No eligible videos found')
    for folder in folders:
        dest=out/folder.name; dest.mkdir(); runs=[]
        for video in A.find_videos_in_folder(folder):
            index+=1; work=dest/video.stem; work.mkdir()
            A.emit_progress(progress_callback,stage='video_start',video_index=index,total_videos=total,folder_name=folder.name,video_name=video.name,percent=0.)
            try:
                report=E.measure(video,work,A,False)
                if annotate and report['status']=='COMPLETE_UNVALIDATED':
                    try: report['visual_outputs']=V.render(video,work,A)
                    except Exception as e:
                        report['visual_outputs']={'status':'ERROR','error':repr(e)}
                        A.emit_log(log_callback,f'{video.name}: VISUAL OUTPUT ERROR: {e}')
                if report['status']=='COMPLETE_UNVALIDATED':
                    src=work/(video.stem+'_data.csv'); result=convert(src,dest/src.name); result['video_name']=video.name; runs.append(result)
                    for suffix in ('_plot.png',):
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
    E.dump(out/'summary.json',dict(version='2.0 RC5',status='NOT_VALIDATED',videos=reports))
    archive=out.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob('*'):
            if p.is_file(): z.write(p,p.relative_to(out))
    A.emit_log(log_callback,f'UPLOAD: {archive}'); A.emit_progress(progress_callback,stage='all_done',percent=100.,video_index=total,total_videos=total)
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument('root',nargs='?',type=Path); p.add_argument('--no-video',action='store_true',help='Regression only: skip all visual outputs'); a=p.parse_args()
    if a.root: run(a.root,print,annotate=not a.no_video)
    else:
        import LiftHeightAnalyzer as A
        A.run_batch_analysis=run
        root=A.tk.Tk(); app=A.LiftHeightAnalyzerApp(root); root.title('Lift Height Analyzer v2.0 RC5'); root.mainloop()
if __name__=='__main__': main()

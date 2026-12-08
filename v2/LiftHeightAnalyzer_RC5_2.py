"""Final release candidate: frozen measurement engine, automatic visual outputs."""
import argparse, time, zipfile, shutil
from pathlib import Path
import numpy as np
from LiftHeightAnalyzer_RC2 import E, ENGINE, SOURCE, convert
import FinalVisualsProgress as V
import builtins, traceback
from RC52Integration import measure_review
from contextlib import contextmanager


@contextmanager
def engine_events(video, log, update):
    """Scoped module-local logging adapter; frozen engine bytes are untouched."""
    cap=E.cv2.VideoCapture(str(video))
    try: n=int(cap.get(E.cv2.CAP_PROP_FRAME_COUNT))
    finally: cap.release()
    original_geometry=E.geometry_run
    missing=object()
    original_print=E.__dict__.get('print',missing)
    def forward(*args,**kwargs):
        builtins.print(*args,**kwargs)
        log(" ".join(map(str,args)))
        if len(args)==3 and args[0]==video.name and isinstance(args[1],int):
            update(10+55*min(1,(args[1]+1)/max(1,n)),f"Measuring frame {args[1]+1}/{n}")
    def geometry(*args,**kwargs):
        log("Calibrating rulers and detecting wick geometry")
        update(2,"Calibrating geometry")
        result=original_geometry(*args,**kwargs)
        log("Geometry: "+result["status"])
        update(10,"Geometry assessment complete")
        return result
    E.print=forward
    E.geometry_run=geometry
    try: yield
    finally:
        E.geometry_run=original_geometry
        if original_print is missing: E.__dict__.pop('print',None)
        else: E.print=original_print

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
            def log(message):
                A.emit_log(log_callback,message)
            def update(percent,phase):
                A.emit_progress(progress_callback,stage='live',video_index=index,total_videos=total,folder_name=folder.name,video_name=video.name,percent=percent,phase=phase)
            log(f"Starting {video.name}")
            try:
                with engine_events(video,log,update):
                    report=measure_review(video,work,A,E)
                update(65,"Retrospective review finished")
                log(f"Measurement status: {report['status']}")

                if annotate and report['status']=='COMPLETE_UNVALIDATED':
                    try:
                        def visual(done,n,phase):
                            update(65+30*done/max(1,n),phase)
                            if phase!='Rendering both videos' or done==n or done%300==0: log(f"{phase}: {done}/{n}")
                        log("Generating both videos and ten snapshots")
                        report['visual_outputs']=V.render(video,work,A,progress=visual)
                        log("Visual outputs completed")
                    except Exception as e:
                        report['visual_outputs']={'status':'ERROR','error':repr(e)}
                        A.emit_log(log_callback,f'{video.name}: VISUAL OUTPUT ERROR: {e}')
                if report['status']=='COMPLETE_UNVALIDATED':
                    update(97,"Exporting measurement CSV and plot")
                    src=work/(video.stem+'_data.csv'); result=convert(src,dest/src.name); result['video_name']=video.name; runs.append(result)
                    for suffix in ('_plot.png',):
                        p=work/(video.stem+suffix)
                        if p.exists(): shutil.copy2(p,dest/p.name)
            except Exception as e:
                report={'status':'ERROR','error':repr(e)}
                log(traceback.format_exc())
            report['video']=str(video); E.dump(work/'report.json',report); reports.append(report)
            A.emit_log(log_callback,f"{video.name}: {report['status']} — independent validation pending")
            A.emit_progress(progress_callback,stage='video_done' if report['status']=='COMPLETE_UNVALIDATED' else 'video_failed',video_index=index,total_videos=total,folder_name=folder.name,video_name=video.name,percent=100.)
        if runs:
            A.emit_log(log_callback,f'{folder.name}: aggregating measurements')
            # Preserve frame-index aggregation only for matching time bases.
            ref=runs[0]['time_s']; compatible=all(np.allclose(ref[:min(len(ref),len(r['time_s']))],r['time_s'][:min(len(ref),len(r['time_s']))],rtol=0,atol=1e-6) for r in runs)
            if compatible:
                avg=A.calculate_folder_average(runs); averages[folder.name]=avg; A.save_folder_average_csv(dest/f'{folder.name}_average.csv',avg)
                E.plt.figure(); E.plt.plot(avg['time_s'],avg['mean_mm']); E.plt.fill_between(avg['time_s'],avg['mean_mm']-avg['std_mm'],avg['mean_mm']+avg['std_mm'],alpha=.2); E.plt.xlabel('Time (s)'); E.plt.ylabel('Capillary rise (mm)'); E.plt.savefig(dest/f'{folder.name}_average.png'); E.plt.close()
            else: A.emit_log(log_callback,f'{folder.name}: aggregation HOLD — mismatched time bases')
    if averages: A.save_all_folder_averages_plot(out/'all_folder_averages.png',root.name,averages)
    E.dump(out/'summary.json',dict(version='2.0 RC5.2',status='NOT_VALIDATED',videos=reports))
    archive=out.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        members=[p for p in out.rglob('*') if p.is_file()]
        A.emit_log(log_callback,f'Creating ZIP: {len(members)} files')
        for k,p in enumerate(members,1):
            z.write(p,p.relative_to(out))
            A.emit_progress(progress_callback,stage='archive',percent=100*k/max(1,len(members)),phase=f'Packaging ZIP: {k}/{len(members)} files')

    A.emit_log(log_callback,f'UPLOAD: {archive}'); A.emit_progress(progress_callback,stage='all_done',percent=100.,video_index=total,total_videos=total)
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument('root',nargs='?',type=Path); p.add_argument('--no-video',action='store_true',help='Regression only: skip all visual outputs'); a=p.parse_args()
    if a.root: run(a.root,print,annotate=not a.no_video)
    else:
        import LiftHeightAnalyzer as A
        A.run_batch_analysis=run
        class LiveApp(A.LiftHeightAnalyzerApp):
            def update_progress(self,payload):
                stage=payload.get('stage')
                if stage=='live':
                    p=payload['percent']; i=payload['video_index']; n=payload['total_videos']
                    self.current_progress['value']=p
                    self.overall_progress['value']=100*(i-1+p/100)/max(1,n)
                    self.video_var.set(f"Video {i}/{n}: {payload['video_name']} | {payload['phase']}")
                elif stage=='archive':
                    self.video_var.set(payload['phase'])
                    self.current_progress['value']=payload['percent']
                else: super().update_progress(payload)
        root=A.tk.Tk(); app=LiveApp(root); root.title('Lift Height Analyzer v2.0 RC5.2'); root.mainloop()
if __name__=='__main__': main()

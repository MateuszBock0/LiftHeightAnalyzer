"""RC4: unchanged RC2 measurement pipeline with optional diagnostic rendering."""
import argparse
from pathlib import Path
import LiftHeightAnalyzer_RC2 as R
import DiagnosticVideo as D

def run(root,log_callback=None,progress_callback=None,simple=True,diagnostic=True,minor=False):
    original=R.E.measure
    def measure(video,work,A,annotate=True):
        report=original(video,work,A,simple)
        if diagnostic and report['status']=='COMPLETE_UNVALIDATED':
            try: report['diagnostic_video']=D.render(video,work,A,minor)
            except Exception as e:
                report['diagnostic_video']={'status':'ERROR','error':repr(e)}
                A.emit_log(log_callback,f'{video.name}: diagnostic rendering failed: {e}')
        return report
    R.E.measure=measure
    try: return R.run(root,log_callback,progress_callback,annotate=simple)
    finally: R.E.measure=original

def main():
    p=argparse.ArgumentParser(); p.add_argument('root',nargs='?',type=Path); p.add_argument('--no-video',action='store_true'); p.add_argument('--no-simple',action='store_true'); p.add_argument('--no-diagnostic',action='store_true'); p.add_argument('--minor-lines',action='store_true'); a=p.parse_args()
    simple=not(a.no_video or a.no_simple); diagnostic=not(a.no_video or a.no_diagnostic); minor=a.minor_lines
    if a.root: run(a.root,print,simple=simple,diagnostic=diagnostic,minor=minor)
    else:
        import tkinter as tk
        from tkinter import ttk
        import LiftHeightAnalyzer as A
        win=tk.Tk(); win.title('RC4 video output'); win.resizable(False,False)
        s=tk.BooleanVar(value=simple); d=tk.BooleanVar(value=diagnostic); m=tk.BooleanVar(value=minor); selected=[]
        for label,var in [('Simple marked video',s),('Full diagnostic video',d),('Include 1 mm calibration lines',m)]: ttk.Checkbutton(win,text=label,variable=var).pack(anchor='w',padx=20,pady=8)
        def start(): selected.extend([s.get(),d.get(),m.get()]); win.destroy()
        ttk.Button(win,text='Launch analyser',command=start).pack(pady=12); win.mainloop()
        if not selected: return
        def batch(root,log_callback=None,progress_callback=None): return run(root,log_callback,progress_callback,*selected)
        A.run_batch_analysis=batch; A.main()
if __name__=='__main__': main()

import csv,json,math,threading,queue,sys
from pathlib import Path
import cv2
from RelativeFront import Detector,CONFIG
from integrated_review import integrate
from segment_export import export as export_segmented

def load_rows(path):
    with open(path,newline='') as f: rows=list(csv.DictReader(f))
    for r in rows:
        r['frame']=int(r['frame']); r['candidates']=json.loads(r['candidates'])
        for k in ('aligned_y','image_y','dy','score','final_y','final_image_y','relative_px'):
            if k in r:r[k]=float(r[k]) if r[k] else None
    if [r['frame'] for r in rows]!=list(range(len(rows))): raise ValueError('Non-contiguous frames')
    return rows

def analyse(video,profile,progress=lambda x:None):
    cap=cv2.VideoCapture(str(video)); rows=[]
    try:
        ok,im=cap.read()
        if not ok: raise ValueError('Cannot read video')
        d=Detector(im,*CONFIG[profile])
        while ok:
            rows.append(d.measure(im,len(rows),True)); progress(len(rows)); ok,im=cap.read()
    finally:cap.release()
    return integrate(rows)

def decide(rows,i,y):
    r=rows[i]
    if y is not None and (i==0 or not any(float(v)==y for v,s in r['candidates'])):raise ValueError('Choose an existing image candidate')
    r.update(final_y=y,final_image_y=None if y is None else y+r['dy'],final_status='HOLD_MANUAL' if y is None else 'REVIEW_ACCEPTED',visual_review='USER_DECISION')
    ref=rows[60]['final_y'] if len(rows)>60 else None
    for a in rows:a['relative_px']=None if ref is None or a['final_y'] is None else ref-a['final_y']

def export(video,rows,out,progress=lambda x:None):
    export_segmented(video,rows,out,progress)

def automatic_profile(video):
    from GeometryAuto import identify
    return identify(video,CONFIG)

def process(video,progress):
    import time
    p=Path(video)
    profile=automatic_profile(p)
    out=p.parent/(p.stem+'_RC53_'+str(time.time_ns()))
    progress('Analysing video',0)
    rows=analyse(p,profile,lambda n:progress('Analysing video',n))
    progress('Exporting results',0)
    export(p,rows,out,lambda n:progress('Exporting results',n))
    held=sum(r['final_y'] is None for r in rows)
    (out/'summary.txt').write_text(f'Profile: {profile} (image-based, provisional)\nFrames: {len(rows)}\nHOLD: {held}\nRelative pixels only; no verified physical zero.\n',encoding='utf-8')
    # Plot measured relative displacement, leaving HOLD gaps unconnected.
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    cap=cv2.VideoCapture(str(p))
    fps=cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not math.isfinite(fps) or fps<=0: raise ValueError('Invalid FPS')
    fig,ax=plt.subplots(figsize=(10,5))
    ax.plot([r['frame']/fps for r in rows],[float('nan') if r['relative_px'] is None else r['relative_px'] for r in rows])
    ax.set(xlabel='Time [s]',ylabel='Relative displacement [px at 540 x 960]',title='Capillary front displacement — physical zero unverified')
    ax.grid(True,alpha=.3)
    fig.tight_layout()
    fig.savefig(out/'trajectory.png',dpi=180)
    plt.close(fig)
    return out, len(rows), held

def gui():
    import tkinter as tk
    from tkinter import ttk,filedialog,messagebox
    import os
    root=tk.Tk();root.title('LiftHeightAnalyzer RC5.3 — automatic');root.geometry('560x300')
    q=queue.Queue(); result=None
    status=tk.StringVar(value='Choose a video to start automatic analysis.')
    ttk.Label(root,text='LiftHeightAnalyzer',font=('Segoe UI',20,'bold')).pack(pady=(24,8))
    ttk.Label(root,textvariable=status,wraplength=500,justify='center').pack(pady=12)
    progress=ttk.Progressbar(root,mode='indeterminate',length=460);progress.pack(pady=8)
    def choose():
        nonlocal result
        p=filedialog.askopenfilename(filetypes=[('Video','*.mp4 *.avi *.mov'),('All files','*.*')])
        if not p:return
        result=None;open_btn.configure(state='disabled');select_btn.configure(state='disabled');progress.start(12)
        def worker():
            try:q.put(('done',process(p,lambda s,n:q.put(('progress',f'{s}: {n} frames')))))
            except Exception as e:q.put(('error',str(e)))
        threading.Thread(target=worker,daemon=True).start()
    def open_results():
        if result is not None:os.startfile(str(result))
    def poll():
        nonlocal result
        while not q.empty():
            k,v=q.get()
            if k=='progress':status.set(v)
            else:
                progress.stop();select_btn.configure(state='normal')
                if k=='error':status.set('Analysis stopped.');messagebox.showerror('Analysis error',v)
                else:
                    result,n,h=v;status.set(f'Finished: {n} frames, {h} HOLD. Results saved beside video.');open_btn.configure(state='normal')
        root.after(100,poll)
    select_btn=ttk.Button(root,text='Choose video',command=choose);select_btn.pack(pady=10)
    open_btn=ttk.Button(root,text='Open results',command=open_results,state='disabled');open_btn.pack()
    root.after(100,poll);root.mainloop()
def self_test():
    import tkinter as tk
    from GeometryAuto import SIGNATURES
    from ScaleCalibration import ScaleCalibration
    assert len(SIGNATURES)==3
    c=ScaleCalibration([100,150,200,250],[102,152,202,252],5.0)
    assert abs(c.coordinate(176)-7.5)<1e-9
    assert abs(c.relative_rise(152,202)-5.0)<1e-9
    assert c.coordinate(80) is None
    root=tk.Tk(); root.withdraw(); root.update_idletasks(); root.destroy()
    print('RC53_SELF_TEST_PASS')

if __name__=='__main__':
    if '--self-test' in sys.argv:self_test()
    else:gui()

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

def gui():
    import tkinter as tk
    from tkinter import ttk,filedialog,messagebox
    from PIL import Image,ImageTk
    root=tk.Tk();root.title('LiftHeightAnalyzer RC5.3 — development'); rows=[]; video=None; q=queue.Queue(); busy=False
    profile=tk.StringVar(value='Top1mI'); status=tk.StringVar(value='Select video and matching geometry profile'); idx=tk.IntVar(); choice=tk.StringVar()
    bar=ttk.Frame(root);bar.pack(fill='x'); image=tk.Label(root);image.pack(); info=ttk.Label(root,textvariable=status);info.pack(); combo=ttk.Combobox(root,textvariable=choice,state='readonly');combo.pack()
    def show(*_):
        if not rows:return
        i=max(0,min(len(rows)-1,idx.get()));r=rows[i]; cap=cv2.VideoCapture(video);cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,im=cap.read();cap.release()
        if not ok:return
        im=cv2.resize(im,(540,960)); y=r['final_image_y']
        if y is not None:cv2.line(im,(0,round(y)),(539,round(y)),(0,255,0),2)
        pic=ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(cv2.resize(im,(360,640)),cv2.COLOR_BGR2RGB)));image.configure(image=pic);image.image=pic
        combo['values']=['HOLD']+[str(v) for v,s in r['candidates']];choice.set('HOLD' if r['final_y'] is None else str(r['final_y']));status.set(f'Frame {i}: {r["final_status"]} | relative px: {r["relative_px"]}')
    def open_video():
        nonlocal video,rows
        if busy:return
        p=filedialog.askopenfilename(filetypes=[('Video','*.mp4 *.avi *.mov')])
        if p:video=p;rows=[];status.set(p)
    def load():
        nonlocal rows
        if busy or not video:return
        p=filedialog.askopenfilename(filetypes=[('CSV','*.csv')])
        if p:
            try:rows=load_rows(p);scale.configure(to=len(rows)-1);idx.set(0);show()
            except Exception as e:messagebox.showerror('Error',str(e))
    def start(fn):
        nonlocal busy
        if busy:return
        busy=True
        def worker():
            try:q.put(('done',fn()))
            except Exception as e:q.put(('error',str(e)))
        threading.Thread(target=worker,daemon=True).start()
    def run():
        if video:
            v,p=video,profile.get();start(lambda:analyse(v,p,lambda n:q.put(('progress',n))))
    def save():
        if not rows or busy:return
        p=filedialog.askdirectory()
        if p:start(lambda:export(video,rows,p,lambda n:q.put(('progress',n))))
    def accept():
        if rows and not busy:
            try:decide(rows,idx.get(),None if choice.get()=='HOLD' else float(choice.get()));show()
            except Exception as e:messagebox.showerror('Error',str(e))
    def poll():
        nonlocal busy,rows
        while not q.empty():
            k,v=q.get()
            if k=='progress':status.set(f'Processed {v} frames')
            else:
                busy=False
                if k=='error':messagebox.showerror('Error',v)
                elif v is not None:rows=v;scale.configure(to=len(rows)-1);idx.set(0);show()
                else:status.set('Export complete')
        root.after(100,poll)
    for label,fn in [('Video',open_video),('Load CSV',load),('Analyse',run),('Export',save)]:ttk.Button(bar,text=label,command=fn).pack(side='left')
    ttk.Combobox(bar,textvariable=profile,values=list(CONFIG),state='readonly',width=12).pack(side='left');ttk.Button(root,text='Apply candidate / HOLD',command=accept).pack();scale=tk.Scale(root,from_=0,to=0,orient='horizontal',variable=idx,command=show);scale.pack(fill='x');root.after(100,poll);root.mainloop()
if __name__=='__main__':gui()

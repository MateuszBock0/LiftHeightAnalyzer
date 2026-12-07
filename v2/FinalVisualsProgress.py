"""Read-only rendering of frozen geometry and final measurement CSV."""
import csv,json,math
from pathlib import Path
import cv2
import numpy as np

def render(video,work,A,minor=False,progress=None):
    g=json.loads((work/'geometry.json').read_text())['frames'][0]; best=g['selected']
    scale=json.loads((work/'scale.json').read_text()); lines=A.generate_measurement_lines(scale)
    center=A.get_sample_center_line(tuple(best['left']),tuple(best['right']))
    with (work/(video.stem+'_data.csv')).open(newline='') as f: rows=list(csv.DictReader(f))
    cap=cv2.VideoCapture(str(video)); writer=None; simple_writer=None; output=work/(video.stem+'_diagnostic.mp4'); tmp=work/(video.stem+'_diagnostic.partial.mp4')
    simple=work/(video.stem+'_marked.mp4'); simple_tmp=work/(video.stem+'_marked.partial.mp4')
    snapshots=work/'snapshots'; snapshots_tmp=work/'snapshots.partial'
    try:
        ok,first=cap.read(); fps=cap.get(cv2.CAP_PROP_FPS); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not ok or fps<=0 or n!=len(rows): raise RuntimeError('Diagnostic source/frame count mismatch')
        if progress: progress(0,n,"Preparing visual calibration")
        _,ref,l,r=A.find_ruler_reference_frame(cap,first,fps,n,log_callback=None)
        positions=A.build_scale_positions(lines,l,r,center); zero=next(q for q in positions if q['value']==0)['y']
        if abs(int(zero)-float(rows[0]['front_y_final_measured_px']))>0: raise RuntimeError('Diagnostic zero differs from measured zero')
        cap.set(cv2.CAP_PROP_POS_FRAMES,0)
        H,W=first.shape[:2]; w,h=W//2,H//2; panel=180
        def pt(x,y): return (round(x*w/W),round(y*h/H))
        def line(im,a,b,c,t=1): cv2.line(im,a,b,c,t,cv2.LINE_AA)
        def txt(im,s,x,y,c=(235,235,235),size=.48): cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,c,1,cv2.LINE_AA)
        blue=(255,160,50); cyan=(255,220,100); yellow=(40,220,255); pink=(220,80,240); red=(50,60,255); green=(70,240,80); white=(235,235,235); orange=(0,165,255)
        lx,ly,lw,lh,_=l; rx,ry,rw,rh,_=r
        lo,hi=g['y_range']; hi=min(hi,int(zero))
        snapshots_tmp.mkdir()
        steps={}
        for j,k in enumerate(np.rint(np.linspace(0,n-1,10)).astype(int),1): steps.setdefault(int(k),[]).append(j)
        for i,row in enumerate(rows):
            if int(row['frame'])!=i: raise RuntimeError('Nonsequential measurement CSV')
            ok,im=cap.read()
            if not ok: raise RuntimeError(f'Diagnostic decode failed at {i}')
            view=cv2.resize(im,(w,h)); canvas=np.zeros((h+panel,w,3),np.uint8); canvas[:h]=view
            for x,y,bw,bh,_ in (l,r): cv2.rectangle(canvas,pt(x,y),pt(x+bw,y+bh),blue,2)
            for q in lines:
                v=q['value']; major=v%5==0
                if not major and not minor: continue
                c=red if v==0 else cyan; a=pt(lx+lw,q['left_y']); b=pt(rx,q['right_y']); line(canvas,a,b,c,2 if v==0 else 1)
                if major: txt(canvas,str(v)+' mm',a[0]+3,a[1]-3,c,.42)
            for k in ('left','right'):
                coeff=best[k]; line(canvas,pt(np.polyval(coeff,lo),lo),pt(np.polyval(coeff,hi),hi),yellow,2)
            if g.get('outer_lines'):
                for coeff in g['outer_lines']: line(canvas,pt(np.polyval(coeff,lo),lo),pt(np.polyval(coeff,hi),hi),pink,2)
            for y in range(int(lo),int(hi),32):
                end=min(y+15,hi); line(canvas,pt(np.polyval(center,y),y),pt(np.polyval(center,end),end),white)
            valid=bool(row['height_final_measured_mm']); status=row['status']; c=green if valid else orange
            if valid:
                yy=float(row['front_y_final_measured_px']); line(canvas,pt(np.polyval(best['left'],yy),yy),pt(np.polyval(best['right'],yy),yy),green,3)
            height=f"{float(row['height_final_measured_mm']):.3f} mm" if valid else 'UNRESOLVED'
            txt(canvas,f"Frame {i}/{n-1} | t={float(row['time_s']):.3f} s | h={height} | {status}",12,h+23,c,.55)
            txt(canvas,f"Frozen geometry: {best['method']} | reference frame {ref} | not independently validated",12,h+45,white,.48)
            for j,(label,col) in enumerate([('Ruler boxes',blue),('Calibration lines',cyan),('Zero reference',red),('Wick edges',yellow),('Outer edges (estimated)' if g.get('outer_lines') else 'Outer edges unavailable',pink),('Centreline',white),('Final front / initial zero',green),('Unresolved: no front',orange)]):
                x=12+(j%2)*(w//2); y=h+68+(j//2)*23; line(canvas,(x,y-4),(x+22,y-4),col,2); txt(canvas,label,x+29,y,col,.45)
            if writer is None:
                writer=cv2.VideoWriter(str(tmp),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h+panel))
                if not writer.isOpened(): raise RuntimeError('Cannot open diagnostic writer')
            writer.write(canvas)
            # Minimal view: measured line and large current value only.
            minimal=view.copy()
            if valid: line(minimal,pt(np.polyval(best['left'],yy),yy),pt(np.polyval(best['right'],yy),yy),green,5)
            label=height
            font=cv2.FONT_HERSHEY_SIMPLEX; size=max(.8,w/480); thick=max(2,round(w/240))
            (tw,th),base=cv2.getTextSize(label,font,size,thick)
            cv2.rectangle(minimal,(8,8),(min(w-1,tw+32),th+base+30),(15,15,15),-1)
            cv2.putText(minimal,label,(20,th+18),font,size,c,thick,cv2.LINE_AA)
            if simple_writer is None:
                simple_writer=cv2.VideoWriter(str(simple_tmp),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
                if not simple_writer.isOpened(): raise RuntimeError('Cannot open simple writer')
            simple_writer.write(minimal)
            for j in steps.get(i,[]):
                from SnapshotView import snapshot
                photo=snapshot(canvas[:h],scale,g,row,i,n,j,video.stem)
                path=snapshots_tmp/f'Step_{j:02d}_{float(row["time_s"]):06.3f}s.png'
                if not cv2.imwrite(str(path),photo): raise RuntimeError('Snapshot write failed')
                if progress: progress(i+1,n,f'Snapshot {j}/10 saved')
            if progress and ((i+1)%100==0 or i+1==n): progress(i+1,n,'Rendering both videos')
        if progress: progress(n,n,"Finalising video files")
        writer.release(); writer=None
        simple_writer.release(); simple_writer=None
        tmp.replace(output); simple_tmp.replace(simple); snapshots_tmp.rename(snapshots)
        return {'status':'COMPLETE','file':output.name,'frames':n,'simple_file':simple.name,'snapshots':10,'minor_lines':minor,'geometry':'frozen; ruler reference reconstructed from source'}
    finally:
        cap.release()
        if writer is not None: writer.release()
        if simple_writer is not None: simple_writer.release()
        if tmp.exists(): tmp.unlink()
        if simple_tmp.exists(): simple_tmp.unlink()
        if snapshots_tmp.exists():
            import shutil
            shutil.rmtree(snapshots_tmp)

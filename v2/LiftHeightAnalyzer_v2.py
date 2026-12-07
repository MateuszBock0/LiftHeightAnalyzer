"""LiftHeightAnalyzer v2.0 RC1: standalone headless measurement engine.
Requires original LiftHeightAnalyzer.py for calibration and geometry primitives.
Experimental, not independently validated. Original source is never edited.
"""
import argparse,csv,json,traceback,time,zipfile,hashlib
from pathlib import Path
from types import SimpleNamespace
import cv2,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def edge_candidates(im, left, right, lo, hi, step, blur, minratio, maxratio, penalty):
    h,w=im.shape[:2]; lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.float32)
    score=cv2.GaussianBlur(lab[:,:,1]-penalty*lab[:,:,0],blur,0)
    grad=cv2.Sobel(score,cv2.CV_32F,1,0,ksize=3); rows=[]
    for y in range(max(lo,5),min(hi,h-5),step):
        l=left[0]*y+left[1]; r=right[0]*y+right[1]; width=r-l; c=(l+r)/2
        a,b,d,e=[int(round(c+k*width)) for k in (-.55,-.02,.02,.55)]
        a=max(1,a); b=min(w-2,b); d=max(1,d); e=min(w-2,e)
        row=dict(y=y,coarse_left=l,coarse_right=r,search_left_start=a,search_left_end=b,search_right_start=d,search_right_end=e)
        if width<=0 or b<=a or e<=d: row['reason']='invalid_window'
        else:
            x=a+int(np.argmax(grad[y,a:b+1])); z=d+int(np.argmin(grad[y,d:e+1])); ratio=(z-x)/width; ls=float(grad[y,x]); rs=float(-grad[y,z]); row.update(left=x,right=z,width_ratio=ratio,left_strength=ls,right_strength=rs)
            row['reason']='too_narrow' if ratio<minratio else 'too_wide' if ratio>maxratio else 'polarity' if min(ls,rs)<=0 else 'accepted'
        rows.append(row)
    return rows

def dump(p,x):
    p.write_text(json.dumps(x,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else list(v)))

def geometry(im,A,scale,zero,nominal,substrate):
    h,w=im.shape[:2]; l,r,lo,hi=A.detect_coarse_sample_edges(im)
    hi=min(hi,int(min(zero['left_y'],zero['right_y'])))
    if hi-lo<100: raise ValueError('Insufficient above-liquid region')
    yy=np.array([(q['left_y']+q['right_y'])/2 for q in scale]); mm=np.array([q['value'] for q in scale]); mid=(yy[1:]+yy[:-1])/2; px=np.abs(np.diff(yy)/np.diff(mm))
    def local(y): return np.interp(y,mid,px)
    step=max(1,int(A.SAMPLE_EDGE_ROW_STEP_REL*h)); blur=(A.odd_number(A.SAMPLE_EDGE_BLUR_X_REL*w),A.odd_number(A.SAMPLE_EDGE_BLUR_Y_REL*h))
    rows=edge_candidates(im,l,r,lo,hi,step,blur,0,2,.12); valid=[q for q in rows if q['reason']=='accepted']; results=[]
    # Independent optical search for outer copper edges: grayscale gradient,
    # outside the coarse strip, near nominal half substrate width from centre.
    gray=cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(9,7),0); g=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)
    outer=[]
    for y in range(max(lo,int(yy[0])),min(hi,int(yy[-1])),step):
        c=(np.polyval(l,y)+np.polyval(r,y))/2; s=local(y); d=substrate*s/2
        windows=[(max(1,int(c-1.3*d)),min(w-2,int(c-.7*d))), (max(1,int(c+.7*d)),min(w-2,int(c+1.3*d)))]
        if any(b<=a for a,b in windows): continue
        xs=[a+int(np.argmax(abs(g[y,a:b+1]))) for a,b in windows]; strengths=[float(abs(g[y,x])) for x in xs]
        if min(strengths)>=10: outer.append((y,*xs,*strengths))
    outer_lines=None
    if len(outer)>=30:
        o=np.array(outer); a=A.robust_fit_x_as_function_of_y(o[:,1],o[:,0]); b=A.robust_fit_x_as_function_of_y(o[:,2],o[:,0]); pred=np.column_stack([np.polyval(a,o[:,0]),np.polyval(b,o[:,0])]); err=float(np.median(abs(pred-o[:,1:3]))); cov=np.ptp(o[:,0])/max(1,min(hi,yy[-1])-max(lo,yy[0]));
        if err<=5 and cov>=.7 and np.all(pred[:,1]>pred[:,0]): outer_lines=(a,b)
    def add(name,a,b,pts):
        if len(pts)<30: raise ValueError('Insufficient points')
        y=np.array([q['y'] for q in pts]); x=np.array([[q['left'],q['right']] for q in pts]); pred=np.column_stack([np.polyval(a,y),np.polyval(b,y)]); widths=pred[:,1]-pred[:,0]; expected=nominal*local(y); residual=float(np.median(abs(x-pred)/expected[:,None])); coverage=len(set(np.clip(((y-lo)/(hi-lo)*10).astype(int),0,9)))/10
        calibrated=(y>=yy[0])&(y<=yy[-1]); ratios=widths[calibrated]/expected[calibrated]; error=float(np.median(abs(ratios-1))) if len(ratios) else 999.; variation=float(np.ptp(widths)/np.median(expected)); outer_error=None
        if outer_lines:
            ow=np.polyval(outer_lines[1],y)-np.polyval(outer_lines[0],y); outer_error=float(np.median(abs(widths/ow-nominal/substrate)))
        eligible=bool(coverage>=.8 and residual<=.1 and error<=.25 and variation<=.25 and np.all(widths>0) and (outer_error is None or outer_error<=.15))
        results.append(dict(method=name,left=a,right=b,coverage=coverage,residual=residual,local_width_error=error,width_variation=variation,substrate_ratio_error=outer_error,points=len(pts),eligible=eligible,score=error+residual+variation+1-coverage+(outer_error or 0)))
    for name in ['M01_legacy','M02_gradient','M03_mask']:
        try:
            if name=='M01_legacy':
                a,b,_,_=A.refine_sample_edges(im,l,r,lo,hi); pts=[q for q in valid if A.SAMPLE_WIDTH_MIN_RATIO<=q['width_ratio']<=A.SAMPLE_WIDTH_MAX_RATIO]
            elif name=='M02_gradient':
                pts=[q for q in valid if .75<= (q['right']-q['left'])/(nominal*local(q['y']))<=1.25]; y=[q['y'] for q in pts]; a=A.robust_fit_x_as_function_of_y([q['left'] for q in pts],y); b=A.robust_fit_x_as_function_of_y([q['right'] for q in pts],y)
            else: a,b=l,r; pts=valid
            add(name,a,b,pts)
        except Exception as e: results.append(dict(method=name,eligible=False,error=str(e)))
    eligible=sorted([m for m in results if m['eligible']],key=lambda m:m['score']); best=eligible[0] if eligible else None
    if best and len(eligible)>1:
        y=np.linspace(lo,hi,20)
        if any(max(np.max(abs(np.polyval(best[k],y)-np.polyval(other[k],y))) for k in ('left','right'))> .15*nominal*np.median(px) for other in eligible[1:]): best=None
    return dict(selected=best,methods=results,y_range=[lo,hi],outer_lines=outer_lines,outer_points=len(outer),local_scale_px_mm=px,local_scale_y=mid,rows=rows)

def geometry_run(v,A,dest,args):
    cap=cv2.VideoCapture(str(v)); frames=[]
    try:
        ok,first=cap.read()
        if not ok: raise RuntimeError('Cannot decode')
        fps=cap.get(cv2.CAP_PROP_FPS); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); im,idx,l,r=A.find_ruler_reference_frame(cap,first,fps,n,log_callback=print)
        lm=A.detect_major_ruler_marks(im,l,'left'); rm=A.detect_major_ruler_marks(im,r,'right'); scale=A.select_top_down_major_scale(A.pair_major_marks(lm,rm,im.shape[0])); zero=next(q for q in A.generate_measurement_lines(scale) if q['value']==0); dump(dest/'scale.json',scale)
        for i in range(int(idx),min(n,int(idx)+5)):
            cap.set(cv2.CAP_PROP_POS_FRAMES,i); ok,f=cap.read()
            if not ok: continue
            try:
                g=geometry(f,A,scale,zero,args.wick_mm,args.substrate_mm); rows=g.pop('rows'); fields=sorted(set().union(*(q.keys() for q in rows)))
                with (dest/f'rows_{i}.csv').open('w',newline='') as file:
                    wr=csv.DictWriter(file,fieldnames=fields); wr.writeheader(); wr.writerows(rows)
                view=f.copy(); lo,hi=g['y_range']
                for m in g['methods']:
                    if 'left' not in m: continue
                    for k in ('left','right'):
                        line=m[k]; cv2.line(view,(round(np.polyval(line,lo)),lo),(round(np.polyval(line,hi)),hi),{'M01_legacy':(255,0,0),'M02_gradient':(0,255,0),'M03_mask':(0,255,255)}[m['method']],3)
                if g['outer_lines']:
                    for line in g['outer_lines']: cv2.line(view,(round(np.polyval(line,lo)),lo),(round(np.polyval(line,hi)),hi),(255,0,255),3)
                cv2.imwrite(str(dest/f'overlay_{i}.png'),view); g['frame']=i; frames.append(g)
            except Exception: frames.append(dict(frame=i,error=traceback.format_exc(),selected=None))
    finally: cap.release()
    base=frames[0] if frames else {}; best=base.get('selected'); stable=False; drift=None
    if best and len(frames)==5 and all(f.get('selected') for f in frames):
        y=np.linspace(*base['y_range'],20); drift=float(max(np.max(abs(np.polyval(best[k],y)-np.polyval(f['selected'][k],y))) for f in frames for k in ('left','right'))); stable=drift<=.1*args.wick_mm*np.median(base['local_scale_px_mm'])
    report=dict(status='PROVISIONAL_STABLE' if stable else 'HOLD',frames=frames,drift_px=drift,horizontal_scale='vertical proxy; outer edge candidate is not independently calibrated',tracking='NOT_REQUESTED')
    dump(dest/'geometry.json',report)
    return report

def smooth(x,n):
    return cv2.GaussianBlur(x.astype('float32').reshape(-1,1),(1,n),0).ravel()

def profiles(im,left,right,zero):
    y=np.arange(int(zero)-1,max(0,int(zero)-1400),-1)
    x=np.rint((left[0]*y+left[1])[:,None]+(right[0]*y+right[1]-left[0]*y-left[1])[:,None]*np.linspace(.2,.8,81)).astype(int)
    strip=im[y[:,None],x]; L=cv2.cvtColor(strip,cv2.COLOR_BGR2LAB)[:,:,0].astype(float)
    return y,smooth(np.median(L,axis=1),15),smooth(np.std(L,axis=1),15)

def candidates(L,T,L0,T0):
    d=L0-L; td=np.abs(T-T0); n=len(L); idx=np.arange(35,n-35)
    def step(v):
        c=np.r_[0,np.cumsum(v)]; return (c[idx]-c[idx-30])/30-(c[idx+30]-c[idx])/30
    a=-step(L); b=step(d); c=step(td)
    def norm(v): return v/max(1,np.percentile(np.abs(v),95))
    scores=[norm(a),norm(b),norm(c)]; combined=.35*scores[0]+.5*scores[1]+.15*scores[2]
    return idx,scores+[combined]

def select(idx,s,y,sy,sh,history):
    peaks=np.where((s[1:-1]>=s[:-2])&(s[1:-1]>=s[2:]))[0]+1
    peaks=np.unique(np.r_[peaks,np.argmax(s)])
    peaks=sorted(peaks,key=lambda i:s[i],reverse=True)
    distinct=[]
    for i in peaks:
        h=float(np.interp(y[idx[i]],sy,sh))
        if all(abs(h-q[1])>=1 for q in distinct): distinct.append((int(i),h,float(s[i])))
        if len(distinct)==5: break
    # Soft continuity penalty, not a monotonic constraint. Reset after gaps.
    prior=float(np.median(history)) if history else None
    ranked=sorted([(i,h,v,v-(0 if prior is None else min(.35,.07*abs(h-prior)))) for i,h,v in distinct],key=lambda q:q[3],reverse=True)
    i,h,v,score=ranked[0]; margin=score-ranked[1][3] if len(ranked)>1 else float('inf')
    reason='accepted' if v>.5 and margin>=.10 else 'weak' if v<=.5 else 'ambiguous'
    return i,h,reason,margin,ranked

def num(x):
    try:
        v=float(x); return v if np.isfinite(v) else None
    except (ValueError,TypeError): return None

def reject(rows):
    h=[num(r['adaptive_mm']) for r in rows]; flags=[]
    for i in range(1,len(h)-2):
        if h[i] is None: continue
        before=[x for x in h[max(0,i-3):i] if x is not None]; after=[x for x in h[i+1:i+4] if x is not None]
        if not before or len(after)<2: continue
        a,b=float(np.median(before)),float(np.median(after))
        # Conservative isolated excursion: neighbours agree, candidate differs greatly from both.
        if abs(a-b)<=2 and min(abs(h[i]-a),abs(h[i]-b))>5 and (h[i]-a)*(h[i]-b)>0: flags.append(i)
    return flags

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def measure(video,dest,A,annotate=True):
    report=geometry_run(video,A,dest,SimpleNamespace(wick_mm=5.,substrate_mm=10.))
    if report['status']!='PROVISIONAL_STABLE':
        return dict(status='HOLD_GEOMETRY',geometry=report)
    best=report['frames'][0]['selected']; scale=json.loads((dest/'scale.json').read_text())
    lines=A.generate_measurement_lines(scale)
    center=A.get_sample_center_line(tuple(best['left']),tuple(best['right']))
    cap=cv2.VideoCapture(str(video)); rows=[]; history=[]; gaps=0
    try:
        ok,first=cap.read(); fps=cap.get(cv2.CAP_PROP_FPS); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not ok or not np.isfinite(fps) or fps<=0 or n<=0: raise RuntimeError('Invalid video')
        im,ref,l,r=A.find_ruler_reference_frame(cap,first,fps,n,log_callback=print)
        positions=A.build_scale_positions(lines,l,r,center)
        zero=float(next(q['y'] for q in positions if q['value']==0))
        sy=np.array([(q['left_y']+q['right_y'])/2 for q in scale]+[zero]); sh=np.array([q['value'] for q in scale]+[0]); order=np.argsort(sy); sy,sh=sy[order],sh[order]
        if not np.isfinite(sy).all() or np.any(np.diff(sy)<=0): raise ValueError('Invalid calibration')
        cap.set(cv2.CAP_PROP_POS_FRAMES,0)
        for i in range(n):
            ok,im=cap.read()
            if not ok: raise RuntimeError(f'Decode failed at {i}')
            y,L,T=profiles(im,best['left'],best['right'],zero)
            if i==0: L0,T0=L,T
            idx,scores=candidates(L,T,L0,T0); q,h,reason,margin,ranked=select(idx,scores[-1],y,sy,sh,history)
            yy=int(y[idx[q]])
            if i==0: h=0.; reason='initial_zero'; yy=int(zero)
            accepted=reason in ('accepted','initial_zero')
            if accepted: history=(history+[h])[-5:]; gaps=0
            else:
                gaps+=1
                if gaps>=5: history=[]
            rows.append(dict(frame=i,time_s=i/fps,adaptive_mm=h if accepted else None,reason=reason,front_y_px=yy,margin=margin if np.isfinite(margin) else None))
            if i%300==0: print(video.name,i,reason,flush=True)
        flags=set(reject(rows))
        for i,r in enumerate(rows):
            r['height_final_measured_mm']=None if i in flags else r['adaptive_mm']
            r['status']='isolated_excursion' if i in flags else r['reason']
            r['front_y_final_measured_px']=r['front_y_px'] if r['height_final_measured_mm'] is not None else None
        with (dest/(video.stem+'_data.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        plt.plot([r['time_s'] for r in rows],[np.nan if r['height_final_measured_mm'] is None else r['height_final_measured_mm'] for r in rows]); plt.xlabel('Time (s)'); plt.ylabel('Capillary rise (mm)'); plt.savefig(dest/(video.stem+'_plot.png'),dpi=150); plt.close()
        if annotate:
            cap.set(cv2.CAP_PROP_POS_FRAMES,0); writer=None
            try:
                for r in rows:
                    ok,im=cap.read()
                    if not ok: raise RuntimeError('Annotation decode failed')
                    view=cv2.resize(im,None,fx=.5,fy=.5); h=r['height_final_measured_mm']; color=(0,255,0) if h is not None else (0,0,255)
                    if h is not None:
                        yy=r['front_y_px']; cv2.line(view,(int(np.polyval(best['left'],yy)/2),yy//2),(int(np.polyval(best['right'],yy)/2),yy//2),color,2)
                    cv2.putText(view,f"{r['time_s']:.2f}s {r['status']} "+(f'{h:.2f} mm' if h is not None else 'UNRESOLVED'),(15,40),cv2.FONT_HERSHEY_SIMPLEX,.7,color,2)
                    if writer is None:
                        writer=cv2.VideoWriter(str(dest/(video.stem+'_marked.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),fps,(view.shape[1],view.shape[0]))
                        if not writer.isOpened(): raise RuntimeError('Cannot create marked video')
                    writer.write(view)
            finally:
                if writer is not None: writer.release()
        return dict(status='COMPLETE_UNVALIDATED',frames=n,accepted=sum(r['height_final_measured_mm'] is not None for r in rows),rejected_frames=sorted(flags),geometry=report,initial_contact='frame 0 assumed; requires manual confirmation',geometry_scope='first five reference frames only')
    finally: cap.release()

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('videos',nargs='+',type=Path); p.add_argument('--out',type=Path,default=Path('../Test/AFT_Results')); p.add_argument('--no-video',action='store_true'); a=p.parse_args()
    import LiftHeightAnalyzer as A
    videos=[v.resolve() for v in a.videos]
    if any(not v.is_file() for v in videos): p.error('Every input must be an existing video file')
    if len(set(videos))!=len(videos): p.error('Duplicate video input')
    out=a.out.resolve()/f'v2_rc1_{time.time_ns()}'; out.mkdir(parents=True); reports=[]
    for i,v in enumerate(videos):
        dest=out/f'{i+1:02d}_{v.stem}'; dest.mkdir()
        try: r=measure(v,dest,A,not a.no_video)
        except Exception: r=dict(status='ERROR',traceback=traceback.format_exc())
        r.update(video=str(v),video_sha256=sha(v)); dump(dest/'report.json',r); reports.append(r); print(v.name,r['status'],flush=True)
    dump(out/'summary.json',dict(version='2.0 RC1',status='NOT_VALIDATED',source_sha256=sha(Path(A.__file__)),engine_sha256=sha(Path(__file__)),videos=reports))
    archive=out.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob('*'):
            if f.is_file() and f.suffix!='.mp4': z.write(f,f.relative_to(out))
    print('UPLOAD:',archive)
if __name__=='__main__': main()

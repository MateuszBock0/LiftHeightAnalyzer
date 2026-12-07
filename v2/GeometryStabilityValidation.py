"""Read-only sampled geometry audit for frozen RC2. No measurement changes."""
import argparse,csv,json,time,zipfile,traceback
from pathlib import Path
import cv2,numpy as np
import LiftHeightAnalyzer_RC2 as R
import LiftHeightAnalyzer_v2 as E
import LiftHeightAnalyzer as A

def register(ref,cur,mask):
    p=cv2.goodFeaturesToTrack(ref,250,.01,7,mask=mask)
    if p is None: return None
    q,s,_=cv2.calcOpticalFlowPyrLK(ref,cur,p,None,winSize=(31,31),maxLevel=3)
    if q is None: return None
    b,t,_=cv2.calcOpticalFlowPyrLK(cur,ref,q,None,winSize=(31,31),maxLevel=3)
    if b is None: return None
    good=(s.ravel()==1)&(t.ravel()==1)&(np.linalg.norm((b-p).reshape(-1,2),axis=1)<1)
    x=p.reshape(-1,2)[good]; y=q.reshape(-1,2)[good]
    if len(x)<12:return None
    m,inl=cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=1.5)
    if m is None:return None
    k=inl.ravel().astype(bool)
    if k.sum()<12:return None
    d=np.median(y[k]-x[k],axis=0); span=np.ptp(x[k],axis=0)
    return dict(dx=float(d[0]),dy=float(d[1]),scale=float(np.hypot(m[0,0],m[1,0])),rotation_deg=float(np.degrees(np.arctan2(m[1,0],m[0,0]))),inliers=int(k.sum()),fraction=float(k.mean()),span_x=float(span[0]),span_y=float(span[1]),matrix=m.tolist())

def audit(v,d,interval):
    d.mkdir(); cap=cv2.VideoCapture(str(v)); rows=[]; details=[]
    try:
        ok,first=cap.read(); fps=cap.get(cv2.CAP_PROP_FPS); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not ok or not np.isfinite(fps) or fps<=0 or n<1:raise ValueError('Invalid video')
        ref,idx,l,r=A.find_ruler_reference_frame(cap,first,fps,n,log_callback=print)
        idx=int(idx); scale=A.select_top_down_major_scale(A.pair_major_marks(A.detect_major_ruler_marks(ref,l,'left'),A.detect_major_ruler_marks(ref,r,'right'),ref.shape[0])); zero=next(q for q in A.generate_measurement_lines(scale) if q['value']==0)
        base=E.geometry(ref,A,scale,zero,5.,10.); best=base['selected']; base.pop('rows',None); E.dump(d/'reference.json',dict(frame=idx,geometry=base,scale=scale))
        if best is None:raise ValueError('No eligible reference geometry')
        lo,hi=base['y_range']; gray=cv2.cvtColor(ref,cv2.COLOR_BGR2GRAY); h,w=gray.shape; masks={}
        for name,a,b in [('background_left',.02,.15),('background_right',.85,.98)]:
            mask=np.zeros_like(gray); mask[int(.1*h):int(.8*h),int(a*w):int(b*w)]=255; masks[name]=mask
        for name,a,b in [('wick_upper',.1,.35),('wick_middle',.35,.6)]:
            mask=np.zeros_like(gray)
            for y in range(int(lo+a*(hi-lo)),int(lo+b*(hi-lo))):
                x,z=[np.polyval(best[k],y) for k in ('left','right')]; mask[y,max(0,int(x+.15*(z-x))):min(w,int(z-.15*(z-x)))]=255
            masks[name]=mask
        # Ruler marks are re-detected independently; background masks are candidate regions only.
        indices=sorted(set([0,idx,n-1]+[min(n-1,round(t*fps)) for t in np.arange(0,n/fps,interval)]+[min(n-1,round(t*fps)) for t in np.arange(0,1.01,.1)]))
        for i in indices:
            row=dict(frame=i,time_s=i/fps); rows.append(row); detail=dict(frame=i); details.append(detail)
            cap.set(cv2.CAP_PROP_POS_FRAMES,i); ok,f=cap.read()
            if not ok:row['status']='DECODE_FAILED';continue
            cur=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)
            for name,mask in masks.items():
                reg=register(gray,cur,mask); detail[name]=reg
                if reg:
                    for k in ('dx','dy','scale','rotation_deg','inliers','fraction','span_x','span_y'):row[name+'_'+k]=reg[k]
            try:
                ll=A.detect_major_ruler_marks(f,l,'left'); rr=A.detect_major_ruler_marks(f,r,'right'); sc=A.select_top_down_major_scale(A.pair_major_marks(ll,rr,h)); old={q['value']:q for q in scale}; common=[q for q in sc if q['value'] in old]; row['ruler_matches']=len(common)
                if len(common)>=5:
                    for k in ('left_y','right_y'):row['ruler_'+k+'_median_shift_px']=float(np.median([q[k]-old[q['value']][k] for q in common]))
                    mm=np.array([q['value'] for q in common]); yy=np.array([(q['left_y']+q['right_y'])/2 for q in common]); yy0=np.array([(old[q['value']]['left_y']+old[q['value']]['right_y'])/2 for q in common]); row['ruler_scale_ratio']=float(np.polyfit(mm,yy,1)[0]/np.polyfit(mm,yy0,1)[0])
            except Exception as e:row['ruler_error']=str(e)
            try:
                g=E.geometry(f,A,scale,zero,5.,10.); g.pop('rows',None); detail['geometry']=g; sel=g['selected']; row['status']='SELECTED' if sel else 'NO_ELIGIBLE_GEOMETRY'
                if sel:
                    a=max(lo,g['y_range'][0]); b=min(hi,g['y_range'][1]); row['overlap_fraction']=max(0,b-a)/(hi-lo)
                    if b>a:
                        y=np.linspace(a,b,30); dl=np.polyval(sel['left'],y)-np.polyval(best['left'],y); dr=np.polyval(sel['right'],y)-np.polyval(best['right'],y); row.update(method=sel['method'],left_median_shift_px=float(np.median(dl)),right_median_shift_px=float(np.median(dr)),max_edge_shift_px=float(max(abs(dl).max(),abs(dr).max())),width_change_px=float(np.median(dr-dl)))
                view=f.copy()
                for obj,col in [(best,(255,255,0)),(sel,(0,255,0))]:
                    if obj:
                        for k in ('left','right'):cv2.line(view,(round(np.polyval(obj[k],lo)),lo),(round(np.polyval(obj[k],hi)),hi),col,3)
                if i==idx or i==n-1 or i<fps or round(i/fps)%5==0 or row['status']!='SELECTED' or row.get('max_edge_shift_px',0)>10:
                    cv2.imwrite(str(d/f'overlay_{i:06}.jpg'),cv2.resize(view,None,fx=.5,fy=.5),[cv2.IMWRITE_JPEG_QUALITY,90])
            except Exception as e:row.update(status='GEOMETRY_ERROR',error=str(e))
            print(v.name,i,row['status'],flush=True)
        return dict(video=str(v),status='DIAGNOSTIC_ONLY',reference_frame=idx,fps=fps,frames=n,sampled=len(rows),selected=sum(q.get('status')=='SELECTED' for q in rows))
    finally:
        cap.release(); E.dump(d/'details.json',details)
        if rows:
            with (d/'samples.csv').open('w',newline='') as f:
                wr=csv.DictWriter(f,fieldnames=sorted(set().union(*(q.keys() for q in rows))));wr.writeheader();wr.writerows(rows)
            fig,ax=E.plt.subplots();
            for k in ('left_median_shift_px','right_median_shift_px','background_left_dx','background_right_dx','wick_upper_dx','wick_middle_dx'):
                ax.plot([q['time_s'] for q in rows],[q.get(k,np.nan) for q in rows],label=k)
            ax.set(xlabel='Time (s)',ylabel='Horizontal displacement (px)');ax.legend(fontsize=6);fig.savefig(d/'displacement.png',dpi=150);E.plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('videos',nargs='+',type=Path);p.add_argument('--interval',type=float,default=1);p.add_argument('--output',type=Path,default=Path('../Test/AFT_Results'));a=p.parse_args()
    if not np.isfinite(a.interval) or a.interval<=0:p.error('interval must be positive')
    if E.sha(Path(E.__file__))!=R.ENGINE or E.sha(Path(A.__file__))!=R.SOURCE:raise RuntimeError('Frozen source hash mismatch')
    out=a.output.resolve()/f'geometry_stability_{time.time_ns()}';out.mkdir(parents=True);reports=[]
    for j,v in enumerate(a.videos):
        try:reports.append(audit(v.resolve(),out/f'{j:02}_{v.stem}',a.interval))
        except Exception:reports.append(dict(video=str(v),status='ERROR',traceback=traceback.format_exc()))
    E.dump(out/'summary.json',dict(status='DIAGNOSTIC_ONLY',interval_s=a.interval,engine_sha=R.ENGINE,source_sha=R.SOURCE,videos=reports))
    archive=out.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob('*'):
            if f.is_file():z.write(f,f.relative_to(out))
    print('UPLOAD:',archive)
if __name__=='__main__':main()

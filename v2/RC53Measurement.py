from LiftHeightAnalyzer_v2 import *

def measure(video,dest,A,annotate=True,motion_rois=None,zero_reference=None,verified_scale=None):
    report=geometry_run(video,A,dest,SimpleNamespace(wick_mm=5.,substrate_mm=10.))
    if report['status']!='PROVISIONAL_STABLE':
        return dict(status='HOLD_GEOMETRY',geometry=report)
    best=report['frames'][0]['selected']; scale=json.loads((dest/'scale.json').read_text())
    if verified_scale is not None:
        from RC53Calibration import validate_scale
        scale=validate_scale(verified_scale)
    from CalibrationGuard import validate_zero
    inferred=A.calculate_zero_anchor(scale) if verified_scale is None else next(q for q in scale if q['value']==0)
    zero_status=validate_zero(inferred,zero_reference)
    if zero_status!='ZERO_VERIFIED':
        return dict(status=zero_status,geometry=report)
    lines=A.generate_measurement_lines(scale) if verified_scale is None else None
    center=A.get_sample_center_line(tuple(best['left']),tuple(best['right']))
    cap=cv2.VideoCapture(str(video)); rows=[]; history=[]; gaps=0; captured=[]
    try:
        ok,first=cap.read(); fps=cap.get(cv2.CAP_PROP_FPS); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not ok or not np.isfinite(fps) or fps<=0 or n<=0: raise RuntimeError('Invalid video')
        im,ref,l,r=A.find_ruler_reference_frame(cap,first,fps,n,log_callback=print)
        if verified_scale is None:
            positions=A.build_scale_positions(lines,l,r,center)
            zero=float(next(q['y'] for q in positions if q['value']==0))
            sy=np.array([(q['left_y']+q['right_y'])/2 for q in scale]+[zero]); sh=np.array([q['value'] for q in scale]+[0])
        else:
            sy=np.array([(q['left_y']+q['right_y'])/2 for q in scale]); sh=np.array([q['value'] for q in scale])
            zero=float(sy[sh==0][0])
        order=np.argsort(sy); sy,sh=sy[order],sh[order]
        if not np.isfinite(sy).all() or np.any(np.diff(sy)<=0): raise ValueError('Invalid calibration')
        adapter=None
        if motion_rois is not None:
            from RC53MotionAdapter import MotionAdapter
            adapter=MotionAdapter(im,motion_rois)
        cap.set(cv2.CAP_PROP_POS_FRAMES,0)
        for i in range(n):
            ok,im=cap.read()
            if not ok: raise RuntimeError(f'Decode failed at {i}')
            if adapter is not None:
                aligned=adapter.prepare(i,im)
                if aligned is None:
                    dump(dest/'motion_audit.json',adapter.audit)
                    return dict(status='HOLD_MOTION',frame=i,geometry=report)
                im=aligned
            y,L,T=profiles(im,best['left'],best['right'],zero)
            if i==0: L0,T0=L,T
            idx,scores=candidates(L,T,L0,T0); q,h,reason,margin,ranked=select(idx,scores[-1],y,sy,sh,history)
            captured.append([(float(hh),int(y[idx[j]]),float(v)) for j,hh,v,_ in ranked])
            yy=int(y[idx[q]])
            if i==0: h=0.; reason='initial_zero'; yy=int(zero)
            accepted=reason in ('accepted','initial_zero')
            if accepted: history=(history+[h])[-5:]; gaps=0
            else:
                gaps+=1
                if gaps>=5: history=[]
            rows.append(dict(frame=i,time_s=i/fps,adaptive_mm=h if accepted else None,reason=reason,front_y_px=yy,margin=margin if np.isfinite(margin) else None))
            if i%300==0: print(video.name,i,reason,flush=True)
        if adapter is not None:
            dump(dest/'motion_audit.json',adapter.audit)
        flags=set(reject(rows))
        for i,r in enumerate(rows):
            r['height_final_measured_mm']=None if i in flags else r['adaptive_mm']
            r['status']='isolated_excursion' if i in flags else r['reason']
            r['front_y_final_measured_px']=r['front_y_px'] if r['height_final_measured_mm'] is not None else None
        from RC53Review import review_rows
        rows=review_rows(rows,captured,dest,video.stem)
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
                        yy=int(r['front_y_final_measured_px'])
                        p=(float(np.polyval(best['left'],yy)),yy)
                        q=(float(np.polyval(best['right'],yy)),yy)
                        if adapter is not None:
                            p=adapter.map_point(r['frame'],*p)
                            q=adapter.map_point(r['frame'],*q)
                        cv2.line(view,tuple(int(round(v/2)) for v in p),tuple(int(round(v/2)) for v in q),color,2)
                    cv2.putText(view,f"{r['time_s']:.2f}s {r['status']} "+(f'{h:.2f} mm' if h is not None else 'UNRESOLVED'),(15,40),cv2.FONT_HERSHEY_SIMPLEX,.7,color,2)
                    if writer is None:
                        writer=cv2.VideoWriter(str(dest/(video.stem+'_marked.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),fps,(view.shape[1],view.shape[0]))
                        if not writer.isOpened(): raise RuntimeError('Cannot create marked video')
                    writer.write(view)
            finally:
                if writer is not None: writer.release()
        return dict(status='COMPLETE_UNVALIDATED',frames=n,accepted=sum(r['height_final_measured_mm'] is not None for r in rows),rejected_frames=sorted(flags),geometry=report,initial_contact='frame 0 assumed; requires manual confirmation',geometry_scope='first five reference frames only')
    finally: cap.release()

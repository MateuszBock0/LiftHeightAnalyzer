import csv, shutil
import numpy as np
import pandas as pd
from RetrospectiveTrajectory import protected_review

def measure_review(video,work,A,E):
    captured=[]
    original=E.select
    def select(idx,s,y,sy,sh,history):
        result=original(idx,s,y,sy,sh,history)
        captured.append([(float(h),int(y[idx[j]]),float(v)) for j,h,v,_ in result[4]])
        return result
    E.select=select
    try:
        report=E.measure(video,work,A,False)
    finally:
        E.select=original
    if report['status']!='COMPLETE_UNVALIDATED': return report
    src=work/(video.stem+'_data.csv')
    with src.open(newline='') as f: rows=list(csv.DictReader(f))
    if len(rows)!=len(captured): raise RuntimeError('Candidate/frame mismatch')
    shutil.copy2(src,work/(video.stem+'_original_rc51.csv'))
    data=[]
    for i,(row,cs) in enumerate(zip(rows,captured)):
        if int(row['frame'])!=i: raise RuntimeError('Nonsequential frames')
        h=float(row['height_final_measured_mm']) if row['height_final_measured_mm'] else np.nan
        if i==0: cs=[(0.,int(row['front_y_final_measured_px']),1.)]
        for j in range(5):
            v,y,s=cs[j] if j<len(cs) else (np.nan,np.nan,np.nan)
            data.append(dict(frame=i,rank=j,height_mm=v,y_px=y,score=s,original_mm=h))
    d=pd.DataFrame(data)
    d.to_csv(work/'retrospective_candidates.csv',index=False)
    values,status=protected_review(d)
    if len(values)!=len(rows): raise RuntimeError('Review/frame mismatch')
    for i,(row,h,st) in enumerate(zip(rows,values,status)):
        row['height_original_mm']=row['height_final_measured_mm']
        row['front_y_original_px']=row['front_y_final_measured_px']
        row['review_status']=str(st)
        if st=='UNCHANGED': continue
        if not np.isfinite(h):
            row.update(height_final_measured_mm='',front_y_final_measured_px='',status='retrospective_hold')
        else:
            cs=d[(d.frame==i)&(np.isclose(d.height_mm,h,rtol=0,atol=1e-8))]
            if cs.empty: raise RuntimeError('Review value has no image candidate')
            row.update(height_final_measured_mm=float(h),front_y_final_measured_px=int(cs.iloc[0].y_px),status='retrospective_candidate')
    tmp=src.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(src)
    E.plt.figure()
    E.plt.plot([float(r['time_s']) for r in rows],values)
    E.plt.xlabel('Time (s)');E.plt.ylabel('Capillary rise (mm)')
    E.plt.savefig(work/(video.stem+'_plot.png'),dpi=150);E.plt.close()
    report['retrospective']=dict(status='EXPERIMENTAL',tolerance_mm=.1,reviewed=int(np.sum(status=='REVIEW_CANDIDATE')),hold=int(np.sum(status=='HOLD')))
    report['accepted']=int(np.isfinite(values).sum())
    return report

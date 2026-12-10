import csv
import numpy as np
import pandas as pd
from RetrospectiveTrajectory import protected_review

def review_rows(rows,captured,dest,stem):
    if len(rows)!=len(captured):
        raise ValueError('Candidate/frame mismatch')
    with (dest/(stem+'_original_rc53.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    data=[]
    for i,(row,cs) in enumerate(zip(rows,captured)):
        if row['frame']!=i: raise ValueError('Nonsequential frames')
        h=row['height_final_measured_mm']
        if i==0: cs=[(0.,row['front_y_final_measured_px'],1.)]
        for j in range(5):
            v,y,s=cs[j] if j<len(cs) else (np.nan,np.nan,np.nan)
            data.append(dict(frame=i,rank=j,height_mm=v,y_px=y,score=s,original_mm=np.nan if h is None else h))
    d=pd.DataFrame(data)
    d.to_csv(dest/'retrospective_candidates.csv',index=False)
    values,status=protected_review(d)
    if len(values)!=len(rows) or len(status)!=len(rows): raise ValueError('Review/frame mismatch')
    for i,(row,h,st) in enumerate(zip(rows,values,status)):
        row['height_original_mm']=row['height_final_measured_mm']
        row['front_y_original_px']=row['front_y_final_measured_px']
        row['review_status']=str(st)
        if st=='UNCHANGED': continue
        if not np.isfinite(h):
            row.update(height_final_measured_mm=None,front_y_final_measured_px=None,status='retrospective_hold')
        else:
            cs=d[(d.frame==i)&np.isclose(d.height_mm,h,rtol=0,atol=1e-8)]
            if cs.empty: raise ValueError('No image candidate')
            row.update(height_final_measured_mm=float(h),front_y_final_measured_px=int(cs.iloc[0].y_px),status='retrospective_candidate')
    return rows

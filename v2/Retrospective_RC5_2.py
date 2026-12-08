"""Experimental retrospective audit; no interpolation or cumulative maximum."""
import csv
from pathlib import Path
import numpy as np

def audit(rows, tolerance_mm):
    if not np.isfinite(tolerance_mm) or tolerance_mm < 0:
        raise ValueError("Explicit nonnegative tolerance required")
    h=np.array([float(r['height_final_measured_mm']) if r['height_final_measured_mm'] else np.nan for r in rows])
    flags=set(np.flatnonzero(~np.isfinite(h)).tolist())
    # Flag both sides: the earlier high reading may itself be wrong.
    prev=None
    for i,v in enumerate(h):
        if not np.isfinite(v): continue
        if prev is not None and h[prev]-v>tolerance_mm:
            flags.update(range(prev,i+1))
        prev=i
    return sorted(flags)

def review(rows, candidates, tolerance_mm):
    """Candidates are (height_mm, pixel_y, image_score) from original images.
    Only unique image-supported candidates between adjacent unflagged anchors
    are proposed. Proposals are not validated measurements.
    """
    flags=set(audit(rows,tolerance_mm)); out=[]
    for i,r in enumerate(rows):
        original=r['height_final_measured_mm']
        q=dict(r,height_original_mm=original,height_reprocessed_mm='',front_y_reprocessed_px='',review_status='UNCHANGED')
        if i in flags:
            q['review_status']='HOLD'
            # Use immediate trusted boundaries of the flagged interval.
            a=i-1
            while a in flags: a-=1
            b=i+1
            while b in flags: b+=1
            lo=float(rows[a]['height_final_measured_mm']) if a>=0 else -np.inf
            hi=float(rows[b]['height_final_measured_mm']) if b<len(rows) else np.inf
            valid=[(h,y,s) for h,y,s in candidates.get(i,[]) if s>.5 and lo-tolerance_mm<=h<=hi+tolerance_mm]
            valid.sort(key=lambda c:c[2],reverse=True)
            if valid and (len(valid)==1 or valid[0][2]-valid[1][2]>=.10):
                h,y,s=valid[0]
                q.update(height_reprocessed_mm=h,front_y_reprocessed_px=y,review_status='PROPOSED_IMAGE_CANDIDATE')
        out.append(q)
    # Reject mutually inconsistent proposals, including across gaps.
    merged=[dict(r,height_final_measured_mm=(r['height_reprocessed_mm'] if r['review_status']=='PROPOSED_IMAGE_CANDIDATE' else r['height_original_mm'] if r['review_status']=='UNCHANGED' else '')) for r in out]
    for i in audit(merged,tolerance_mm):
        if out[i]['review_status']=='PROPOSED_IMAGE_CANDIDATE':
            out[i].update(height_reprocessed_mm='',front_y_reprocessed_px='',review_status='HOLD')
    return out

def capture(video,work,A,E):
    """Re-run frozen engine and capture its image candidates without editing it."""
    candidates={}; original=E.select
    def select(idx,s,y,sy,sh,history):
        result=original(idx,s,y,sy,sh,history)
        candidates[len(candidates)]=[(float(h),int(y[idx[j]]),float(v)) for j,h,v,_ in result[4]]
        return result
    E.select=select
    try: report=E.measure(video,work,A,False)
    finally: E.select=original
    return report,candidates

def main():
    import argparse
    import LiftHeightAnalyzer as A
    from LiftHeightAnalyzer_RC2 import E,ENGINE,SOURCE
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('video',type=Path); p.add_argument('output',type=Path)
    p.add_argument('--tolerance-mm',type=float,required=True)
    a=p.parse_args()
    if E.sha(Path(E.__file__))!=ENGINE or E.sha(Path(A.__file__))!=SOURCE: raise RuntimeError('Frozen source mismatch')
    if not np.isfinite(a.tolerance_mm) or a.tolerance_mm<0: p.error('Invalid tolerance')
    a.output.mkdir(parents=True,exist_ok=False)
    report,candidates=capture(a.video,a.output,A,E)
    if report['status']!='COMPLETE_UNVALIDATED': raise RuntimeError(report['status'])
    with (a.output/(a.video.stem+'_data.csv')).open(newline='') as f: rows=list(csv.DictReader(f))
    result=review(rows,candidates,a.tolerance_mm)
    with (a.output/'retrospective_review.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0])); w.writeheader(); w.writerows(result)
    E.dump(a.output/'retrospective_report.json',dict(status='EXPERIMENTAL_NOT_VALIDATED',tolerance_mm=a.tolerance_mm,video_sha256=E.sha(a.video),flagged=len(audit(rows,a.tolerance_mm)),proposed=sum(r['review_status']=='PROPOSED_IMAGE_CANDIDATE' for r in result),candidates=candidates))
if __name__=='__main__': main()

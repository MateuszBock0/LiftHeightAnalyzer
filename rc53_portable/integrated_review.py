"""Direction-neutral review; explicit candidate acceptance only."""
from ReviewFront_v2 import review

def integrate(rows, decisions=None, reference=60):
    decisions=decisions or {}
    out=review(rows)
    for r in out:
        f=r['frame']; y=r['original_y']; flagged=r['review_status']=='REVIEW_JUMP'
        r['final_y']=None if flagged else y
        r['final_status']='HOLD_REVIEW' if flagged else ('HOLD' if y is None else 'CANDIDATE')
        if f in decisions:
            if not flagged or y is None or f==0: raise ValueError(f'Invalid review decision {f}')
            chosen=decisions[f]
            if not any(v==chosen for v,s in r['candidates']): raise ValueError(f'Not an image candidate {f}')
            r['final_y']=chosen; r['final_status']='REVIEW_ACCEPTED'
        r['final_image_y']=None if r['final_y'] is None else r['final_y']+r['dy']
    ref=next((r['final_y'] for r in out if r['frame']==reference),None)
    for r in out: r['relative_px']=None if ref is None or r['final_y'] is None else ref-r['final_y']
    return out

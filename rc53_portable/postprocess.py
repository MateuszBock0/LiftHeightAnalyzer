"""Reject, never replace, frame-derived measurements."""
import math
from bisect import bisect_left


def _longest_nondecreasing_indices(indices,rows):
    """Maximise retained original observations, preferring earlier ties.

    Fenwick tree over discretised observed heights; O(n log n).
    No height is modified and no gap is filled.
    """
    levels=sorted({rows[i]['height_mm'] for i in indices})
    tree=[(0,0)]*(len(levels)+1)
    previous={}
    best=(0,0)
    for i in indices:
        pos=bisect_left(levels,rows[i]['height_mm'])+1
        j=pos; prior=(0,0)
        while j:
            prior=max(prior,tree[j]);j-=j&-j
        previous[i]=(-prior[1]-1) if prior[0] else None
        current=(prior[0]+1,-i-1)
        best=max(best,current)
        j=pos
        while j<len(tree):
            tree[j]=max(tree[j],current);j+=j&-j
    keep=set()
    i=-best[1]-1 if best[0] else None
    while i is not None:
        keep.add(i);i=previous[i]
    return keep


def validate_rows(rows):
    """Reject isolated excursions, then enforce nondecreasing observed heights."""
    out=[dict(r,raw_height_mm=r['height_mm'],
              raw_image_y=r.get('image_y'),raw_status=r.get('status'),rejection_reason=None) for r in rows]

    def reject(i,reason):
        r=out[i]
        r['height_mm']=None
        if 'image_y' in r:
            r['image_y']=None
        if 'aligned_y' in r:
            r['aligned_y']=None
        r['status']='INVALID_POST'
        r['rejection_reason']=reason

    valid=[]
    for i,r in enumerate(rows):
        h=r['height_mm']
        if h is None:
            continue
        if not math.isfinite(h) or h<0:
            reject(i,'NONPHYSICAL_HEIGHT')
        else:
            valid.append(i)
    for a,b,c in zip(valid,valid[1:],valid[2:]):
        if c-a>4:
            continue
        x,y,z=[rows[i]['height_mm'] for i in (a,b,c)]
        if abs(x-z)<=.25 and abs(y-x)>.5 and abs(y-z)>.5:
            reject(b,'ISOLATED_EXCURSION')
    eligible=[i for i in valid if out[i]['height_mm'] is not None]
    keep=_longest_nondecreasing_indices(eligible,out)
    for i in eligible:
        if i not in keep:
            reject(i,'NONMONOTONIC_EXCLUSION')
    return out

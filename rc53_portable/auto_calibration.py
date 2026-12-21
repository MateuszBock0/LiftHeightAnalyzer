"""Optical calibration for the graduated two-ruler copper wick fixture."""
import cv2
import numpy as np
from scipy.signal import find_peaks


def _runs(mask):
    ids = np.flatnonzero(mask)
    return [a for a in np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1) if len(a)]


def _count(stats,key):
    if stats is not None:
        stats[key]=stats.get(key,0)+1


def _minor_track(g, x, major, stats=None, weak=False):
    """Match the four 1 mm marks and the actual terminal mark, not the backing."""
    sig = g[:, x-3:x+4].mean(1)
    p, props = find_peaks(sig, prominence=45 if weak else 65, distance=4)
    prom = props["prominences"]
    step = (major[-1] - major[-2]) / 5
    i5 = np.flatnonzero((abs(p-major[-1]) <= 4)&(prom>=65))
    if not len(i5):
        _count(stats,"missing_5mm_anchor")
        return None
    y5 = p[i5[np.argmax(prom[i5])]]
    found = [y5]
    strength = []
    for k in range(1, 5):
        expected = y5 + k*step
        ids = np.flatnonzero(abs(p-expected) <= 3)
        if not len(ids):
            _count(stats,f"missing_{5-k}mm_tick")
            return None
        i = ids[np.argmin(abs(p[ids]-expected))]
        found.append(p[i]); strength.append(prom[i])
    if weak and sum(v>=65 for v in strength)<3:
        _count(stats,"insufficient_strong_minor_marks")
        return None
    fit = np.polyfit(np.arange(5), found, 1)
    if max(abs(np.polyval(fit, np.arange(5))-found)) > 1.25:
        _count(stats,"irregular_minor_spacing")
        return None
    expected = np.polyval(fit, 5)
    ids = np.flatnonzero((abs(p-expected) <= 4.0)&(prom>=65))
    if weak and not len(ids):
        # Near the fluid interface the terminal engraving can be faint.
        # Keep a much narrower search around the observed 1 mm sequence.
        p, props = find_peaks(sig, prominence=15, distance=4)
        ids = np.flatnonzero(abs(p-expected) <= 2.0)
    if not len(ids):
        _count(stats,"missing_terminal_zero")
        return None
    _count(stats,"complete_minor_sequence")
    # Zero must be a measured mark. A stronger, separate backing line is
    # not selected simply for being brighter.
    return [(float(np.mean(strength) - 12*abs(p[i]-expected)),
             np.array(found+[p[i]],float)) for i in ids]


def _coherent_arm(candidates):
    """Require a full sequence to recur across neighbouring columns."""
    return [c for c in candidates if len({q[1] for q in candidates
            if abs(q[1]-c[1])<=3 and np.max(abs(q[2]-c[2]))<=2})>=3]


def _track(g, run, trace=None, weak=False):
    center = int(np.median(run))
    options = []
    stats={} if trace is not None else None
    if trace is not None:
        trace.update(terminal_mode="local_contrast_recovery" if weak else "strict",strip_x=[int(run[0]),int(run[-1])],centre_x=center,
                     major_columns=[],counts=stats,minor_counts={})
    for x in range(center-7, center+8):
        sig = g[:, x-8:x+9].mean(1)
        p, props = find_peaks(sig, prominence=140, distance=30)
        p = p[(p>65)&(p<925)]
        if trace is not None:
            trace['major_columns'].append({'x':x,'peaks_y':p.tolist()})
        for j in range(len(p)-14):
            major = p[j:j+15]
            gaps = np.diff(major)
            _count(stats,"major_windows")
            if np.any((gaps<33)|(gaps>70)) or np.any((gaps[1:]/gaps[:-1]<.80)|(gaps[1:]/gaps[:-1]>1.24)):
                _count(stats,"major_gap_rejected")
                continue
            _count(stats,"major_gap_passed")
            edges = []
            for side in (-1, 1):
                candidates = []
                for distance in range(10, 76):
                    ex = x+side*distance
                    if not 3 <= ex < g.shape[1]-3:
                        continue
                    track = _minor_track(g, ex, major, trace["minor_counts"] if trace is not None else None,weak=weak)
                    if track is not None:
                        candidates.extend((score, ex, ys) for score,ys in track)
                if weak:
                    candidates=_coherent_arm(candidates)
                if candidates:
                    edges.append(sorted(candidates,key=lambda a:a[0],reverse=True))
            if len(edges)!=2:
                _count(stats,"missing_minor_sequence_on_one_or_both_arms")
                continue
            pairs=[(l,r) for l in edges[0] for r in edges[1]
                   if np.max(abs(l[2]-r[2]))<=6]
            if not pairs:
                _count(stats,"minor_arm_disagreement")
                continue
            left,right=max(pairs,key=lambda q:q[0][0]+q[1][0])
            # Interpolate between actual marks on both arms of the same ruler.
            minor = left[2]+(right[2]-left[2])*(x-left[1])/(right[1]-left[1])
            if abs(minor[0]-major[-1])>2.5 or np.max(abs(left[2]-right[2]))>6:
                _count(stats,"minor_major_disagreement")
                continue
            score = np.mean(sig[major])-np.mean(sig)+.5*(left[0]+right[0])
            options.append((score,x,np.r_[major[:-1],minor]))
    if not options:
        if trace is not None:
            if not stats.get('major_windows',0):
                reason='INSUFFICIENT_MAJOR_PEAKS'
            elif not stats.get('major_gap_passed',0):
                reason='MAJOR_SPACING_REJECTED'
            elif stats.get('minor_arm_disagreement',0) or stats.get('minor_major_disagreement',0):
                reason='MINOR_MARK_ALIGNMENT_REJECTED'
            else:
                reason='MINOR_OR_TERMINAL_SEQUENCE_NOT_FOUND'
            trace.update(status='ERROR',reason=reason)
        raise ValueError("Ruler sequence or terminal 1 mm marks not found")
    _,x,y=max(options,key=lambda a:a[0])
    if trace is not None:
        trace.update(status='PASS',selected_x=int(x),selected_ticks_y=y.tolist(),valid_options=len(options))
    return x,y


def select_porous_roi(im, center, top, bottom):
    """Keep the old 20px strip unless it overlaps a reflective copper edge.

    Use the original reference image only; no future frame or fabricated
    observation is involved. Require a continuous darker, red-copper core
    across the calibrated sample length before moving the measurement strip.
    """
    x0=round(center)-10; x1=x0+20
    old=(x0,x1)
    lo=max(0,int(np.ceil(top))); hi=min(im.shape[0],int(np.floor(bottom)))
    if hi-lo<100 or not 0<=x0<x1<=im.shape[1]:
        return old
    band=im[lo:hi].astype(float)
    b,g,r=band.transpose(2,0,1)
    support=((r-b>30)&(r-g>15)).mean(0)
    lum=band.mean((0,2))
    ids=np.arange(max(0,x0-35),min(im.shape[1],x1+35))
    good=ids[support[ids]>=.90]
    if len(good)<20:
        return old
    floor=np.percentile(lum[good],20)
    mask=np.zeros(im.shape[1],dtype=bool)
    mask[good]=lum[good]<=1.25*floor
    cores=[a for a in _runs(mask) if len(a)>=20 and np.any((a>=x0)&(a<x1))]
    if not cores:
        return old
    core=max(cores,key=lambda a:(len(a),-abs(np.mean(a)-center)))
    overlap=int(np.sum((core>=x0)&(core<x1)))
    # Preserve working calibration for strips already mostly in the core.
    if overlap>=16:
        return old
    start=int(np.clip(round(np.mean(core))-10,core[0],core[-1]-19))
    return start,start+20


def fit_porous_axis(im, center, top, bottom):
    """Fit a slanted centreline to repeated local dark-copper cross sections.

    Return None without sufficient coherent evidence. Small holes in the mask
    accommodate texture, not broad reflections. Reject large outliers before
    fitting; keep a 20 pixel strip entirely inside the detected core in most
    reference bands. The model uses only the reference image.
    """
    start=max(50,int(np.ceil(top))); stop=min(im.shape[0]-15,int(np.floor(bottom)))
    ys=np.arange(start,stop,35,dtype=int)
    if len(ys)<8:
        return None
    lo=max(0,round(center)-65); hi=min(im.shape[1],round(center)+66)
    points=[]
    for y in ys:
        band=im[y-12:y+13,lo:hi].astype(float)
        b,g,r=band.transpose(2,0,1)
        support=((r-b>30)&(r-g>15)).mean(0)
        lum=band.mean((0,2)); good=np.flatnonzero(support>=.80)
        if len(good)<20:
            continue
        mask=np.zeros(hi-lo,dtype=bool)
        mask[good]=lum[good]<=1.25*np.percentile(lum[good],20)
        # Bridge isolated one/two pixel holes, never broad light edges.
        for hole in _runs(~mask):
            if len(hole)<=2 and hole[0]>0 and hole[-1]<len(mask)-1:
                mask[hole]=True
        cores=[v+lo for v in _runs(mask) if len(v)>=20 and abs(v.mean()+lo-center)<=45]
        if not cores:
            continue
        core=max(cores,key=lambda v:(len(v),-abs(v.mean()-center)))
        points.append((y,float(core.mean()),int(core[0]),int(core[-1])))
    if len(points)<max(8,int(np.ceil(.70*len(ys)))):
        return None
    pts=np.asarray(points,float); yy,xx,left,right=pts.T
    # Median pairwise slopes are robust to isolated glints / partial bands.
    a,b=np.triu_indices(len(yy),1)
    slope=float(np.median((xx[b]-xx[a])/(yy[b]-yy[a])))
    intercept=float(np.median(xx-slope*yy))
    inliers=abs(xx-(slope*yy+intercept))<=3.5
    if inliers.sum()<max(8,int(np.ceil(.75*len(ys)))):
        return None
    if yy[inliers].min()>ys[0]+70 or yy[inliers].max()<ys[-1]-70:
        return None
    slope,intercept=map(float,np.polyfit(yy[inliers],xx[inliers],1))
    x=slope*yy+intercept
    inside=(x-10>=left-.5)&(x+9<=right+.5)&inliers
    if inside.sum()<max(8,int(np.ceil(.75*len(ys)))) or abs(slope)>.25:
        return None
    ends=intercept+slope*np.array([0,im.shape[0]-1])
    if ends.min()<10 or ends.max()>im.shape[1]-10:
        return None
    return {"slope":slope,"intercept":intercept,"bands_used":int(inside.sum()),
            "bands_total":int(len(ys)),"median_residual_px":float(np.median(abs(xx[inliers]-x[inliers])))}


def axis_ruler_intersections(yl,yr,xl,xr,axis):
    """Intersection of x=a*y+b with each paired tick's measured line."""
    m=(np.asarray(yr,float)-np.asarray(yl,float))/(xr-xl)
    den=1-m*axis['slope']
    if np.any(abs(den)<.5):
        raise ValueError('Ill-conditioned ruler/sample intersection')
    y=(np.asarray(yl,float)+m*(axis['intercept']-xl))/den
    x=axis['slope']*y+axis['intercept']
    if np.any((x<=xl)|(x>=xr)) or not np.all(np.diff(y)>0):
        raise ValueError('Inclined calibration outside paired ruler geometry')
    return y


def paired_rulers_consistent(yl,yr,xl,xr):
    """Permit a small coherent image-space tilt, not isolated mismatched ticks."""
    delta=np.asarray(yr)-np.asarray(yl)
    if np.max(abs(delta))<=7:
        return True
    if np.max(abs(delta))>12 or xr-xl<100:
        return False
    h=np.array(list(range(75,5,-5))+list(range(5,-1,-1)),float)
    predicted=np.polyval(np.polyfit(h,delta,2),h)
    return bool(np.max(abs(delta-predicted))<=3.5 and np.max(abs(np.diff(delta)))<=4)


def calibrate(image, diagnostics=None):
    trace=diagnostics if diagnostics is not None else {}
    trace.update(stage='reference_frame',normalized_size=[540,960],
                 thresholds=dict(major_count=15,major_prominence=140,major_distance_px=30,
                                 major_gap_px=[33,70],major_gap_ratio=[.80,1.24],
                                 minor_prominence=65,minor_distance_px=4,minor_tolerance_px=3,
                                 minor_fit_residual_px=1.25,terminal_tolerance_px=4,
                                 arm_disagreement_px=6,ruler_disagreement_px=7,
                                 weak_minor_prominence=45,weak_terminal_prominence=15,
                                 weak_terminal_tolerance_px=2,coherent_ruler_max_offset_px=12))
    if image is None or image.shape[:2] == (0,0):
        raise ValueError("Empty calibration frame")
    im=cv2.resize(image,(540,960))
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(float)
    b,gr,r=cv2.split(im.astype(float))
    runs=[a for a in _runs(((r-b>30)&(r-gr>15))[:480].mean(0)>.65) if len(a)>=20]
    trace.update(stage="copper_strip",copper_candidates=[[int(a[0]),int(a[-1])] for a in runs])
    if not runs:
        raise ValueError("Copper sample not found")
    copper=max(runs,key=len)
    center=float(np.mean(copper))
    dark=(g[180:700]<85).mean(0)>.60
    strips=[a for a in _runs(dark) if len(a)>=24 and abs(np.mean(a)-center)<180]
    left=[a for a in strips if a[-1]<center-25]
    right=[a for a in strips if a[0]>center+25]
    trace.update(stage='ruler_strips',copper_center_x=center,
                 dark_strips=[[int(a[0]),int(a[-1])] for a in strips],
                 left_strips=[[int(a[0]),int(a[-1])] for a in left],
                 right_strips=[[int(a[0]),int(a[-1])] for a in right])
    if not left or not right:
        raise ValueError("Two ruler strips not found")
    trace.update(stage='ruler_tracks',tracks={})
    results={};failed=[]
    for side, candidates in [('left',left),('right',right)]:
        evidence={};trace['tracks'][side]=evidence
        try:
            results[side]=_track(g,max(candidates,key=len),evidence)
        except ValueError:
            strict_evidence=evidence.copy()
            evidence.clear()
            try:
                results[side]=_track(g,max(candidates,key=len),evidence,weak=True)
            except ValueError:
                failed.append(side)
            evidence["strict_attempt"]=strict_evidence
    if failed:
        trace['failed_sides']=failed
        raise ValueError("Ruler sequence or terminal 1 mm marks not found")
    xl,yl=results['left'];xr,yr=results['right']
    trace.update(stage='ruler_pair',paired_tick_differences_px=abs(yl-yr).tolist())
    if not paired_rulers_consistent(yl,yr,xl,xr):
        raise ValueError("Ruler disagreement")
    trace["stage"]="porous_roi_and_physical_anchors"
    # Calibrate the measuring strip at its actual horizontal position.
    roi=select_porous_roi(im,center,max(yl[1],yr[1]),min(yl[-6],yr[-6]))
    old_roi=(round(center)-10,round(center)+10)
    measurement_center=center if roi==old_roi else sum(roi)/2
    y=yl+(yr-yl)*(measurement_center-xl)/(xr-xl)
    axis=fit_porous_axis(im,center,50,min(yl[-1],yr[-1])-15)
    # Subpixel drift is not meaningful; retain the earlier working strip.
    if axis is not None and abs(axis['slope'])*(y[-1]-y[0])>=3:
        y=axis_ruler_intersections(yl,yr,xl,xr,axis)
        mid=int(round(axis['intercept']+axis['slope']*float(np.mean(y))))
        roi=(mid-10,mid+10)
    else:
        axis=None
    heights=list(range(75,5,-5))+list(range(5,-1,-1))
    # Search all calibrated heights, but avoid the dry reference band and
    # keep the search within the physical zero. The reference stays upper.
    trace["stage"]="complete"
    return {"anchors":[[float(a),float(h)] for a,h in zip(y,heights)],
            "roi":list(roi),
            "roi_axis":axis,
            "background":[40,100],
            "ruler_positions":[int(xl),int(xr)],
            "ruler_evidence":{"left":[[float(v),float(h)] for v,h in zip(yl,heights)],
                              "right":[[float(v),float(h)] for v,h in zip(yr,heights)],
                              "terminal_modes":{side:trace["tracks"][side]["terminal_mode"] for side in ("left","right")},
                              "pair_mode":"strict" if np.max(abs(yl-yr))<=7 else "coherent_image_offset"},
            "search":[max(40,int(np.ceil(y[0]))),min(925,int(np.floor(y[-1]))+1)]}


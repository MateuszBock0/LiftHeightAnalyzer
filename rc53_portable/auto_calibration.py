"""Optical calibration for the graduated two-ruler copper wick fixture."""
import cv2
import numpy as np
from scipy.signal import find_peaks


def _runs(mask):
    ids = np.flatnonzero(mask)
    return [a for a in np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1) if len(a)]


def _minor_track(g, x, major):
    """Match the four 1 mm marks and the actual terminal mark, not the backing."""
    sig = g[:, x-3:x+4].mean(1)
    p, props = find_peaks(sig, prominence=65, distance=4)
    prom = props["prominences"]
    step = (major[-1] - major[-2]) / 5
    i5 = np.flatnonzero(abs(p-major[-1]) <= 4)
    if not len(i5):
        return None
    y5 = p[i5[np.argmax(prom[i5])]]
    found = [y5]
    strength = []
    for k in range(1, 5):
        expected = y5 + k*step
        ids = np.flatnonzero(abs(p-expected) <= 3)
        if not len(ids):
            return None
        i = ids[np.argmin(abs(p[ids]-expected))]
        found.append(p[i]); strength.append(prom[i])
    fit = np.polyfit(np.arange(5), found, 1)
    if max(abs(np.polyval(fit, np.arange(5))-found)) > 1.25:
        return None
    expected = np.polyval(fit, 5)
    ids = np.flatnonzero(abs(p-expected) <= 4.0)
    if not len(ids):
        return None
    # Zero must be a measured mark. A stronger, separate backing line is
    # not selected simply for being brighter.
    return [(float(np.mean(strength) - 12*abs(p[i]-expected)),
             np.array(found+[p[i]],float)) for i in ids]


def _track(g, run):
    center = int(np.median(run))
    options = []
    for x in range(center-7, center+8):
        sig = g[:, x-8:x+9].mean(1)
        p, props = find_peaks(sig, prominence=140, distance=30)
        p = p[(p>65)&(p<925)]
        for j in range(len(p)-14):
            major = p[j:j+15]
            gaps = np.diff(major)
            if np.any((gaps<33)|(gaps>70)) or np.any((gaps[1:]/gaps[:-1]<.80)|(gaps[1:]/gaps[:-1]>1.24)):
                continue
            edges = []
            for side in (-1, 1):
                candidates = []
                for distance in range(10, 76):
                    ex = x+side*distance
                    if not 3 <= ex < g.shape[1]-3:
                        continue
                    track = _minor_track(g, ex, major)
                    if track is not None:
                        candidates.extend((score, ex, ys) for score,ys in track)
                if candidates:
                    edges.append(sorted(candidates,key=lambda a:a[0],reverse=True))
            if len(edges)!=2:
                continue
            pairs=[(l,r) for l in edges[0] for r in edges[1]
                   if np.max(abs(l[2]-r[2]))<=6]
            if not pairs:
                continue
            left,right=max(pairs,key=lambda q:q[0][0]+q[1][0])
            # Interpolate between actual marks on both arms of the same ruler.
            minor = left[2]+(right[2]-left[2])*(x-left[1])/(right[1]-left[1])
            if abs(minor[0]-major[-1])>2.5 or np.max(abs(left[2]-right[2]))>6:
                continue
            score = np.mean(sig[major])-np.mean(sig)+.5*(left[0]+right[0])
            options.append((score,x,np.r_[major[:-1],minor]))
    if not options:
        raise ValueError("Ruler sequence or terminal 1 mm marks not found")
    _,x,y=max(options,key=lambda a:a[0])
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


def calibrate(image):
    if image is None or image.shape[:2] == (0,0):
        raise ValueError("Empty calibration frame")
    im=cv2.resize(image,(540,960))
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(float)
    b,gr,r=cv2.split(im.astype(float))
    runs=[a for a in _runs(((r-b>30)&(r-gr>15))[:480].mean(0)>.65) if len(a)>=20]
    if not runs:
        raise ValueError("Copper sample not found")
    copper=max(runs,key=len)
    center=float(np.mean(copper))
    dark=(g[180:700]<85).mean(0)>.60
    strips=[a for a in _runs(dark) if len(a)>=24 and abs(np.mean(a)-center)<180]
    left=[a for a in strips if a[-1]<center-25]
    right=[a for a in strips if a[0]>center+25]
    if not left or not right:
        raise ValueError("Two ruler strips not found")
    xl,yl=_track(g,max(left,key=len))
    xr,yr=_track(g,max(right,key=len))
    if np.max(abs(yl-yr))>7:
        raise ValueError("Ruler disagreement")
    # Calibrate the measuring strip at its actual horizontal position.
    roi=select_porous_roi(im,center,max(yl[1],yr[1]),min(yl[-6],yr[-6]))
    old_roi=(round(center)-10,round(center)+10)
    measurement_center=center if roi==old_roi else sum(roi)/2
    y=yl+(yr-yl)*(measurement_center-xl)/(xr-xl)
    heights=list(range(75,5,-5))+list(range(5,-1,-1))
    # Search all calibrated heights, but avoid the dry reference band and
    # keep the search within the physical zero. The reference stays upper.
    return {"anchors":[[float(a),float(h)] for a,h in zip(y,heights)],
            "roi":list(roi),
            "background":[40,100],
            "ruler_positions":[int(xl),int(xr)],
            "ruler_evidence":{"left":[[float(v),float(h)] for v,h in zip(yl,heights)],
                              "right":[[float(v),float(h)] for v,h in zip(yr,heights)]},
            "search":[max(40,int(np.ceil(y[0]))),min(925,int(np.floor(y[-1]))+1)]}


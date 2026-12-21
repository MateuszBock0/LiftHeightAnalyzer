"""Experimental image-derived chromatic front candidates (R minus B).
Input profiles are aligned, with four independently sampled strip columns.
No interpolation of measurements or enforcement of a theoretical growth law.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from detector import Candidate

class ChromaticFront:
    def __init__(self, anchors, search, background):
        self.anchors=np.asarray(sorted(anchors,key=lambda a:a[0]),float)
        self.zero=int(np.floor(self.anchors[-1,0]))
        self.background=background
        self.y=np.arange(max(40,search[0]),min(search[1],self.zero-6))
        self.h=np.interp(self.y,self.anchors[:,0],self.anchors[:,1],left=np.nan,right=np.nan)
        self.ref=None

    def candidates(self, profile):
        # OpenCV callers use BGR. R-B attenuates achromatic intensity changes.
        p=np.asarray(profile,float)
        if p.ndim!=3 or p.shape[1:]!=(4,3):
            raise ValueError("Expected (height,4,3) BGR profile")
        chroma=p[:,:,2]-p[:,:,0]
        if self.ref is None:
            self.ref=chroma.copy()
        v=gaussian_filter1d((chroma-self.ref)[:self.zero+1],2,axis=0,mode="nearest")
        lo,hi=self.background
        v-=np.median(v[lo:hi],axis=0)
        b=v.mean(1)
        bg=b[lo:hi]; noise=1.4826*np.median(np.abs(bg-np.median(bg)))
        threshold=max(4.,2.5*noise)
        y=self.y
        cum=np.r_[0.,np.cumsum(b)]
        def mean(l,r): return (cum[r]-cum[l])/(r-l)
        d=mean(y-9,y-2)
        w=mean(y+2,np.minimum(y+12,self.zero+1))
        bd=mean(y-40,y-10)
        bw=mean(y+6,np.minimum(y+32,self.zero+1))
        strength=d-w
        score=strength+.35*(bd-bw)-.5*np.maximum(0,bd-d)
        good=(strength>=threshold)&(bd-bw>=threshold)&(d>=bd-threshold)&np.isfinite(self.h)&(self.h>=0)
        # Reject features confined to a narrow strip: require three of four
        # columns to support the same signed local chromatic edge.
        cc=np.vstack((np.zeros((1,4)),np.cumsum(v,axis=0)))
        wd=np.minimum(y+12,self.zero+1)
        dry=(cc[y-2]-cc[y-9])/7.
        wet=(cc[wd]-cc[y+2])/(wd-y-2)[:,None]
        good&=((dry-wet)>=max(2.,noise)).sum(axis=1)>=3
        return [Candidate(int(y[k]),float(self.h[k]),float(score[k]),True) for k in np.flatnonzero(good)]

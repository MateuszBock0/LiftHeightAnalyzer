"""Physical measurement adapter. Explicit calibration and ROI, no filename inference."""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d
from detector import Tracker, Candidate

class PhysicalDetector:
    def __init__(self, anchors, roi=(250,270), search=(580,882), background=(450,550)):
        a=np.asarray(sorted(anchors),float)
        if a.ndim!=2 or a.shape[1]!=2 or len(a)<2 or not np.isfinite(a).all() or not (np.diff(a[:,0])>0).all() or not (np.diff(a[:,1])<0).all() or not (a[:,1]==0).any():
            raise ValueError('Calibration requires unique increasing y, decreasing mm and explicit zero anchor')
        self.a=a; self.roi=roi; self.background=background; self.y=np.arange(*search); self.ref=None; self.tracker=Tracker()
        if roi[1]-roi[0]!=20 or not 0<=roi[0]<roi[1]<=540 or not 40<=search[0]<search[1]<=925 or not 0<=background[0]<background[1]<=960: raise ValueError('Invalid geometry')
        self.h=np.interp(self.y,a[:,0],a[:,1],left=np.nan,right=np.nan)
    def measure(self,image,frame):
        p=cv2.resize(image,(540,960))[:,self.roi[0]:self.roi[1]].reshape(960,4,5,3).mean((2,3))
        if self.ref is None:self.ref=p.copy()
        a=gaussian_filter1d(p-self.ref,2,axis=0); lo,hi=self.background; a-=np.median(a[lo:hi],axis=0)
        b=gaussian_filter1d((p-self.ref).mean(1),2); b-=np.median(b[lo:hi]); cs=[]
        dry=np.lib.stride_tricks.sliding_window_view(b,6)[self.y-8].mean(1); wet_values=np.lib.stride_tricks.sliding_window_view(b,8)[self.y+2].mean(1)
        for k in np.flatnonzero((dry-wet_values>8)&(wet_values<-10)&np.isfinite(self.h)):
            j,h=self.y[k],self.h[k]
            if not np.isfinite(h):continue
            wet=b[j+2:j+10].mean(); score=b[j-8:j-2].mean()-wet
            if score<=8 or wet>=-10:continue
            d=a[j-8:j-2].mean(0); w=a[j+2:j+10].mean(0)
            optical=((d-w>8)&(w<-10)).sum()>=3 and np.mean(a[j-40:j-12]<-15)<=.1 and np.mean(a[j+12:j+35]<-15)>=.5
            cs.append(Candidate(int(j),float(h),float(score),bool(optical)))
        c,status,boundary=self.tracker.step(cs)
        return dict(frame=frame,aligned_y=c.y if c else None,image_y=c.y if c else None,dy=0.,score=c.score if c else 0.,status=status,candidates=[(v.y,v.score) for v in cs],height_mm=c.h if c else None,boundary_mm=boundary,armed=self.tracker.armed)

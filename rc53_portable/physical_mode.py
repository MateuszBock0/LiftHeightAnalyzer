"""Frame-derived physical front candidates and lower-bound tracking."""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d
from detector import Tracker, Candidate


class PhysicalDetector:
    def __init__(self, anchors, roi=(250,270), search=(580,882), background=(450,550), ruler_positions=None, ruler_evidence=None, roi_axis=None, candidate_mode="brightness"):
        a=np.asarray(sorted(anchors),float)
        if a.ndim!=2 or a.shape[1]!=2 or len(a)<2 or not np.isfinite(a).all() or not (np.diff(a[:,0])>0).all() or not (np.diff(a[:,1])<0).all() or not (a[:,1]==0).any():
            raise ValueError('Calibration requires unique increasing y, decreasing mm and explicit zero anchor')
        self.a=a; self.roi=roi; self.background=background; self.y=np.arange(*search); self.ref=None; self.tracker=Tracker(confirm_jumps=True)
        if roi[1]-roi[0]!=20 or not 0<=roi[0]<roi[1]<=540 or not 40<=search[0]<search[1]<=925 or not 0<=background[0]<background[1]<=960: raise ValueError('Invalid geometry')
        self.roi_axis=roi_axis
        yy=np.arange(960)
        if roi_axis is not None:
            slope=roi_axis['slope']; intercept=roi_axis['intercept']
            if not np.isfinite([slope,intercept]).all() or abs(slope)>.25:
                raise ValueError('Invalid inclined ROI')
            starts=np.rint(intercept+slope*yy).astype(int)-10
        else:
            starts=np.full(960,roi[0],dtype=int)
        self.roi_x=starts[:,None]+np.arange(20)
        if self.roi_x.min()<0 or self.roi_x.max()>=540:
            raise ValueError('ROI extends outside image')
        self.ruler_positions=ruler_positions
        self.ruler_evidence=ruler_evidence
        self.h=np.interp(self.y,a[:,0],a[:,1],left=np.nan,right=np.nan)
        self.motion=None
        if ruler_positions is not None:
            from ruler_stabilization import RulerStabilizer
            self.motion=RulerStabilizer(ruler_positions,a)
        self.zero=int(np.floor(a[a[:,1]==0,0][0]))
        if candidate_mode not in ("brightness","chromatic"):
            raise ValueError("Invalid candidate mode")
        self.candidate_mode=candidate_mode
        self.chromatic=None
        if candidate_mode=="chromatic":
            from chromatic_front import ChromaticFront
            self.chromatic=ChromaticFront(a,search,background)

    def profile(self,view,dx=0,dy=0):
        xs=self.roi_x+dx
        if xs.min()<0 or xs.max()>=view.shape[1]:
            return None
        ys=np.clip(np.arange(960)+dy,0,959)
        strip=view[ys[:,None],xs].reshape(960,4,5,3)
        return strip.mean(2) if self.chromatic is not None else strip.mean((2,3))

    def roi_edges(self,y0,y1,dx=0,dy=0):
        return [((int(self.roi_x[y0,k])+dx,y0+dy),
                 (int(self.roi_x[y1,k])+dx,y1+dy)) for k in (0,-1)]

    def height_guide(self,h,y,dx=0,dy=0):
        # Display an iso-height guide through the measured position, not a
        # claim that the actual wetting front is perfectly straight.
        if self.ruler_positions is None or self.ruler_evidence is None:
            return (0,int(round(y))+dy),(539,int(round(y))+dy)
        xl,xr=self.ruler_positions
        left=np.asarray(self.ruler_evidence['left'],float);right=np.asarray(self.ruler_evidence['right'],float)
        yl=np.interp(h,left[::-1,1],left[::-1,0]);yr=np.interp(h,right[::-1,1],right[::-1,0])
        m=(yr-yl)/(xr-xl)
        center=(self.roi_axis['intercept']+self.roi_axis['slope']*y if self.roi_axis else sum(self.roi)/2)
        return ((xl+dx,int(round(y+m*(xl-center)))+dy),
                (xr+dx,int(round(y+m*(xr-center)))+dy))

    def candidates(self,p):
        if self.chromatic is not None:
            return self.chromatic.candidates(p)
        if self.ref is None:
            self.ref=p.copy()
        a=gaussian_filter1d(p-self.ref,2,axis=0)
        lo,hi=self.background
        a-=np.median(a[lo:hi],axis=0)
        b=a.mean(1)
        noise=1.4826*np.median(abs(b[lo:hi]-np.median(b[lo:hi])))
        contrast=max(5.0,2.5*noise)
        wet_limit=max(5.5,2.5*noise)
        dry_limit=max(4.0,2.5*noise)
        # Compare actual dry and wet sides of each measured edge. Do not
        # use pixels below the physical zero as wet-side evidence.
        cs=[]
        y=self.y
        dry=np.lib.stride_tricks.sliding_window_view(b,6)[y-8].mean(1)
        # A vectorised screen leaves only plausible local contrasts to score.
        cumulative=np.r_[0.,np.cumsum(b)]
        ends=np.minimum(y+10,self.zero+1)
        spans=np.maximum(ends-y-2,1)
        wet=(cumulative[np.maximum(ends,0)]-cumulative[y+2])/spans
        for k in np.flatnonzero(np.isfinite(self.h)&(self.h>=0)&(y+6<=self.zero)&
                                (dry-wet>=contrast)):
            j=int(y[k])
            end=min(j+10,self.zero+1)
            w=b[j+2:end].mean()
            d=dry[k]
            broad_dry=float(np.median(b[max(0,j-40):j-10]))
            wide_dry=float(np.median(b[max(0,j-80):max(1,j-40)]))
            if d-w<contrast or broad_dry-w<wet_limit or d<broad_dry-dry_limit-2 or broad_dry<wide_dry-dry_limit:
                continue
            wet_band=b[j+10:min(j+35,self.zero+1)]
            broad_wet=float(np.median(wet_band)) if len(wet_band)>=5 else float(w)
            ds=a[j-8:j-2].mean(0); ws=a[j+2:end].mean(0)
            local_dry=np.median(a[j-40:j-10],axis=0)
            agreement=int(((ds-ws>max(3.,1.5*noise))&(local_dry-ws>max(3.5,1.5*noise))).sum())
            # Lower contrast specimens may have patchy wet texture; the dry
            # strip and three independently sampled columns still must agree.
            if agreement<3 or broad_dry-broad_wet<max(2.5,noise):
                continue
            score=float(d-w+.25*(broad_dry-w)+.25*(broad_dry-broad_wet)-.5*max(0.,broad_dry-d)-max(0.,wide_dry-broad_dry))
            cs.append(Candidate(j,float(self.h[k]),score,True))
        return cs

    def measure(self,image,frame):
        view=cv2.resize(image,(540,960))
        motion=self.motion.estimate(view) if self.motion else (0,0,1.0)
        p=self.profile(view,*motion[:2]) if motion is not None else None
        if p is None:
            _,_,boundary=self.tracker.step([])
            return dict(frame=frame,aligned_y=None,image_y=None,dx=None,dy=None,
                        geometry_score=None,score=0.,status='GEOMETRY_HOLD',
                        candidates=[],height_mm=None,boundary_mm=boundary,armed=self.tracker.armed)
        dx,dy,geometry_score=motion
        cs=self.candidates(p)
        c,status,boundary=self.tracker.step(cs)
        return dict(frame=frame,aligned_y=c.y if c else None,image_y=c.y+dy if c else None,
                    dx=dx,dy=dy,geometry_score=geometry_score,score=c.score if c else 0.,
                    status=status,candidates=[(v.y,v.score) for v in cs],height_mm=c.h if c else None,
                    boundary_mm=boundary,armed=self.tracker.armed)


"""Translation from independent ruler patches, not the changing wet sample."""
import cv2
import numpy as np


class RulerStabilizer:
    def __init__(self, positions, anchors, radius=8):
        self.positions=positions
        self.radius=radius
        self.templates=None
        y=np.asarray(anchors,float)
        self.top=int(round(np.interp(60,y[::-1,1],y[::-1,0])))
        self.bottom=int(round(np.interp(35,y[::-1,1],y[::-1,0])))
        if self.bottom-self.top<80:
            raise ValueError("Insufficient ruler reference region")

    def estimate(self,image):
        g=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        r=self.radius
        boxes=[(int(x)-32,self.top,int(x)+33,self.bottom) for x in self.positions]
        if self.templates is None:
            self.templates=[g[y0:y1,x0:x1].copy() for x0,y0,x1,y1 in boxes]
        estimates=[]
        for (x0,y0,x1,y1),template in zip(boxes,self.templates):
            if x0-r<0 or y0-r<0 or x1+r>g.shape[1] or y1+r>g.shape[0]:
                return None
            area=g[y0-r:y1+r,x0-r:x1+r]
            scores=cv2.matchTemplate(area,template,cv2.TM_CCOEFF_NORMED)
            _,score,_,(x,y)=cv2.minMaxLoc(scores)
            if score<.85 or x in (0,2*r) or y in (0,2*r):
                return None
            estimates.append((x-r,y-r,score))
        (x1,y1,s1),(x2,y2,s2)=estimates
        if abs(x1-x2)>2 or abs(y1-y2)>2:
            return None
        return int(round((x1+x2)/2)),int(round((y1+y2)/2)),float(min(s1,s2))

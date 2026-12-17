import cv2
import numpy as np
from scipy.signal import find_peaks

def calibrate(image):
    im=cv2.resize(image,(540,960))
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(float)
    b,gr,r=cv2.split(im.astype(float))
    mask=(((r-b>30)&(r-gr>15))[:480].mean(0)>.65).astype("uint8")
    _,_,stats,_=cv2.connectedComponentsWithStats(mask[None,:])
    runs=[(int(w),int(x)) for x,y,w,h,a in stats[1:] if w>=20]
    if not runs: raise ValueError("Copper sample not found")
    w,x=max(runs); center=x+w/2
    tracks=[]
    for lo,hi in [(max(9,int(center-180)),int(center-40)),(int(center+40),min(531,int(center+180)))]:
        options=[]
        for x in range(lo,hi):
            sig=g[:,x-8:x+9].mean(1)
            p,_=find_peaks(sig,prominence=65,distance=30)
            p=p[(p>120)&(p<855)]
            if len(p)==15 and np.all((np.diff(p)>35)&(np.diff(p)<65)):
                options.append((np.mean(sig[p])-np.mean(sig),x,p))
        if not options: raise ValueError("Ruler sequence not found")
        _,x,p=max(options,key=lambda a:a[0])
        expected=p[-1]+(p[-1]-p[-2])
        sig=g[:,x-8:x+9].mean(1)
        q,props=find_peaks(sig,prominence=40,distance=4)
        ids=sorted(np.flatnonzero(abs(q-expected)<=6),key=lambda i:props["prominences"][i],reverse=True)
        if not ids or (len(ids)>1 and props["prominences"][ids[0]]<2*props["prominences"][ids[1]]):
            raise ValueError("Zero tick ambiguous")
        tracks.append((x,np.r_[p,q[ids[0]]]))
    (xl,yl),(xr,yr)=tracks
    if np.max(abs(yl-yr))>7: raise ValueError("Ruler disagreement")
    y=yl+(yr-yl)*(center-xl)/(xr-xl)
    return {"anchors":[[float(a),float(h)] for a,h in zip(y,range(75,-1,-5))],"roi":[round(center)-10,round(center)+10],"search":[580,min(882,int(y[-1]))]}

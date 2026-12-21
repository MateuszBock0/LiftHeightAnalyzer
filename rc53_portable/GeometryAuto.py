import cv2
import numpy as np

# Empirical reference signatures, not a universal geometry calibration.
SIGNATURES={'Top1mI':(113,197,118,121),'Top20sII':(108,193,115,119),'Vert1mIV':(119,206,103,108)}
def identify_frame(im):
    g=cv2.cvtColor(cv2.resize(im,(540,960)),cv2.COLOR_BGR2GRAY)
    xs=np.flatnonzero((g[180:400]<85).mean(0)>.65)
    runs=np.split(xs,np.flatnonzero(np.diff(xs)>1)+1)
    left=[r for r in runs if len(r)>55 and 80<r[0]<150 and r[-1]<220]
    right=[r for r in runs if len(r)>45 and 290<r[0]<370 and r[-1]<440]
    if len(left)!=1 or len(right)!=1: raise ValueError('Ruler edges ambiguous')
    tops=[]
    for r in (left[0],right[0]):
        x=int(np.median(r)); v=(g[:,x-15:x+15]<85).mean(1)
        ys=np.flatnonzero(np.convolve(v,np.ones(20)/20,'valid')[:200]>.65)
        if not len(ys): raise ValueError('Ruler top missing')
        tops.append(int(ys[0]))
    f=np.array([left[0][0],left[0][-1],*tops]); scores=sorted((float(np.linalg.norm(f-np.array(s))),k) for k,s in SIGNATURES.items())
    if scores[0][0]>8 or scores[1][0]-scores[0][0]<1: raise ValueError('Geometry ambiguous')
    return scores[0][1],f.tolist(),scores

def identify(video,configs):
    cap=cv2.VideoCapture(str(video))
    try:
        ok,im=cap.read()
        if not ok: raise ValueError('Cannot read video')
        name,_,_=identify_frame(im)
        if name not in configs: raise ValueError('Unsupported geometry')
        return name
    finally: cap.release()

"""Provisional image-based selection among fixed acquisition geometries.
Reject ambiguous evidence; not a general ruler detector."""
import cv2
import numpy as np

def identify(video,configs):
    cap=cv2.VideoCapture(str(video))
    try:
        ok,im=cap.read()
        if not ok: raise ValueError('Cannot read video geometry')
    finally: cap.release()
    gray=cv2.cvtColor(cv2.resize(im,(540,960)),cv2.COLOR_BGR2GRAY).astype(float)
    scores={}
    for name,(base,xc,rois) in configs.items():
        values=[]
        for x,y,x2,y2 in rois:
            patch=gray[y:y2,x:x2]
            # White horizontal ruler marks on a dark background.
            dark=np.percentile(patch,30)
            contrast=np.percentile(patch,95)-dark
            mask=patch>dark+max(25,contrast*.5)
            profile=mask.mean(axis=1)
            peaks=np.maximum(0,profile[1:]-profile[:-1])
            values.append(float(np.percentile(peaks,95))*min(1,contrast/60))
        scores[name]=min(values)
    ranked=sorted(scores,key=scores.get,reverse=True)
    if len(ranked)<2 or scores[ranked[0]]<.035 or scores[ranked[0]]<1.20*scores[ranked[1]]:
        raise ValueError('Geometry ambiguous: automatic analysis stopped rather than guessing.')
    return ranked[0]

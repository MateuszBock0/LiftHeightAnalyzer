import cv2
import numpy as np

def detect_ticks(gray, top_y, zero_y, edge_x, threshold=150):
    """Rectified ruler ROI; independently verified zero required.
    edge_x is the tick-end column in the rectified ROI.
    """
    if zero_y is None:
        return dict(status='HOLD_ZERO_UNVERIFIED', ticks=[])
    if not (0 <= top_y < zero_y < gray.shape[0] and 0 <= edge_x < gray.shape[1]):
        return dict(status='HOLD_GEOMETRY', ticks=[])
    mask=(gray >= threshold).astype(np.uint8)*255
    mask[:top_y]=0
    mask[zero_y+1:]=0
    lo=max(0,edge_x-2); hi=min(gray.shape[1],edge_x+3)
    active=np.flatnonzero(np.count_nonzero(mask[:,lo:hi],axis=1)>=min(3,hi-lo))
    groups=np.split(active,np.flatnonzero(np.diff(active)>1)+1) if len(active) else []
    ticks=[]
    for g in groups:
        y=int(round(float(np.mean(g))))
        row=mask[y]>0
        if not row[edge_x]: continue
        l=r=edge_x
        while l>0 and row[l-1]: l-=1
        while r+1<len(row) and row[r+1]: r+=1
        ticks.append(dict(y=y,length_px=r-l+1))
    return dict(status='CANDIDATES_ONLY',ticks=ticks,mask=mask)

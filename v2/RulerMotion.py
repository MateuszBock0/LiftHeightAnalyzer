import cv2
import numpy as np

def estimate_translation(reference, frame, rois, radius=20, min_score=.90, agreement_px=2):
    if reference.shape != frame.shape or len(rois)!=2:
        return dict(status='HOLD_GEOMETRY')
    shifts=[]
    for x,y,w,h in rois:
        if min(x,y,w,h)<0 or min(w,h)<3 or x+w>frame.shape[1] or y+h>frame.shape[0]:
            return dict(status='HOLD_GEOMETRY')
        template=reference[y:y+h,x:x+w]
        if np.std(template)<2: return dict(status='HOLD_TEXTURE')
        a,b=max(0,x-radius),max(0,y-radius)
        c,d=min(frame.shape[1],x+w+radius),min(frame.shape[0],y+h+radius)
        scores=cv2.matchTemplate(frame[b:d,a:c],template,cv2.TM_CCOEFF_NORMED)
        _,score,_,(u,v)=cv2.minMaxLoc(scores)
        dx,dy=a+u-x,b+v-y
        if not np.isfinite(score) or score<min_score or max(abs(dx),abs(dy))>=radius:
            return dict(status='HOLD_MATCH')
        shifts.append((dx,dy,score))
    if max(abs(shifts[0][i]-shifts[1][i]) for i in (0,1))>agreement_px:
        return dict(status='HOLD_DISAGREEMENT',matches=shifts)
    return dict(status='TRANSLATION_CONSISTENT',dx=float(np.mean([s[0] for s in shifts])),dy=float(np.mean([s[1] for s in shifts])),matches=shifts)

def align_frame(frame, motion):
    """Align current image to reference coordinates; never accept HOLD."""
    if motion.get('status')!='TRANSLATION_CONSISTENT':
        raise ValueError('Unverified translation')
    dx,dy=float(motion['dx']),float(motion['dy'])
    if not np.isfinite([dx,dy]).all(): raise ValueError('Invalid translation')
    return cv2.warpAffine(frame,np.float32([[1,0,-dx],[0,1,-dy]]),
                          (frame.shape[1],frame.shape[0]),flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT)

def original_point(x,y,motion):
    if motion.get('status')!='TRANSLATION_CONSISTENT':
        raise ValueError('Unverified translation')
    return x+motion['dx'],y+motion['dy']

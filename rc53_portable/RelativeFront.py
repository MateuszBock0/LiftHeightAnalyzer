"""Relative-only front detector for the three development recordings."""
import cv2
import numpy as np
CONFIG={
 'Vert1mIV':(898,260,[(140,140,184,780),(355,145,389,780)]),
 'Top1mI':(889,259,[(115,170,185,550),(330,170,380,550)]),
 'Top20sII':(894,253,[(112,170,180,550),(325,170,375,550)]),
}
class Detector:
 def __init__(self,reference,base,xc,rois):
  self.gray=cv2.cvtColor(cv2.resize(reference,(540,960)),cv2.COLOR_BGR2GRAY)
  self.radius=20 if base==898 else 8; self.min_score=.90 if base==898 else .87; self.rois=rois; self.Y=np.arange(base-1,base-450,-1)
  self.X=np.rint((xc+(self.Y-300)*.032)[:,None]+np.linspace(-12,12,25)).astype(int)
  self.L0,self.T0,*_=self.profile(reference)
 def profile(self,frame):
  im=cv2.resize(frame,(540,960)); g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); shifts=[]
  k=self.radius
  for x,y,x2,y2 in self.rois:
   r=cv2.matchTemplate(g[y-k:y2+k,x-k:x2+k],self.gray[y:y2,x:x2],cv2.TM_CCOEFF_NORMED)
   _,s,_,loc=cv2.minMaxLoc(r); shifts.append((loc[0]-k,loc[1]-k,s))
  dx,dy=np.mean(np.array(shifts)[:,:2],axis=0)
  good=min(s[2] for s in shifts)>=self.min_score and np.max(np.abs(np.array(shifts[0][:2])-shifts[1][:2]))<=2 and all(abs(v)<k for t in shifts for v in t[:2])
  l=cv2.cvtColor(im,cv2.COLOR_BGR2LAB)[:,:,0]; l=cv2.warpAffine(l,np.float32([[1,0,-dx],[0,1,-dy]]),(540,960)); v=l[self.Y[:,None],self.X].astype(float)
  return np.convolve(np.median(v,axis=1),np.ones(5)/5,'same'),np.convolve(v.std(1),np.ones(5)/5,'same'),dy,good
 def measure(self,frame,index,with_candidates=False):
  L,T,dy,good=self.profile(frame); idx=np.arange(12,len(L)-12)
  def step(v):
   q=np.r_[0,np.cumsum(v)]; return (q[idx]-q[idx-9])/9-(q[idx+9]-q[idx])/9
  a,b,d=-step(L),step(self.L0-L),step(abs(T-self.T0)); score=sum(w*v/max(1,np.percentile(abs(v),95)) for w,v in zip([.35,.5,.15],[a,b,d])); j=np.argmax(score)
  valid=index!=0 and good and score[j]>=.5
  y=float(self.Y[idx[j]]) if valid else None
  row=dict(frame=index,aligned_y=y,image_y=y+dy if valid else None,dy=float(dy),score=float(score[j]),status='CANDIDATE' if valid else 'HOLD')
  if with_candidates:
   chosen=[]
   for k in np.argsort(score)[::-1]:
    v=float(self.Y[idx[k]])
    if good and index and score[k]>=.5 and all(abs(v-a[0])>=3 for a in chosen): chosen.append((v,float(score[k])))
    if len(chosen)==12: break
   row['candidates']=chosen
  return row

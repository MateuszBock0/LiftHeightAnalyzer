import numpy as np
import pandas as pd

def solve(h,s,anchors,tol=.1,w=.25,q=.5):
    n,k=h.shape
    allowed=np.isfinite(h)&np.isfinite(s)&(s>=q)
    for i,j in anchors.items():
        allowed[i,:]=False
        allowed[i,j]=np.isfinite(h[i,j]) and s[i,j]>=q
    c=np.where(allowed[0],0.,np.inf); back=[]
    if not np.isfinite(c).any(): return None
    for i in range(1,n):
        d=h[i][None,:]-h[i-1][:,None]
        local=-np.log(np.maximum(s[i],1e-12)/max(np.nanmax(s[i]),1e-12))
        z=c[:,None]+w*d*d+local[None,:]
        z[(d < -tol)|~np.isfinite(d)|~allowed[i][None,:]|~np.isfinite(z)]=np.inf
        b=z.argmin(0); c=z[b,np.arange(k)]; back.append(b)
        if not np.isfinite(c).any(): return None
    j=int(c.argmin()); path=[j]
    for b in back[::-1]: j=int(b[j]); path.append(j)
    return np.array(path[::-1])

def plan(d,tol=.1):
    h=d.pivot(index='frame',columns='rank',values='height_mm').to_numpy(copy=True)
    s=d.pivot(index='frame',columns='rank',values='score').to_numpy(copy=True)
    orig=d.groupby('frame').original_mm.first().to_numpy(copy=True)
    h[0]=0;s[0]=1
    bad=~np.isfinite(orig); ids=np.flatnonzero(np.isfinite(orig))
    drops=np.flatnonzero(np.diff(orig[ids]) < -tol); bad[ids[drops+1]]=True
    intervals=[]; i=1
    while i<len(orig):
        if not bad[i]: i+=1;continue
        l=i-1; r=i
        while r<len(orig):
            z=slice(r,min(r+3,len(orig)))
            if r+3<=len(orig) and np.all(~bad[z]) and np.all(np.abs(h[z,0]-orig[z])<=.05) and np.all(s[z,0]>=.5) and np.all(orig[z]>=orig[l]-tol): break
            r+=1
        intervals.append((l,min(r,len(orig)-1))); i=r+1
    return h,s,orig,intervals

def apply(h,s,orig,intervals):
    out=orig.copy(); status=np.where(np.isfinite(orig),'UNCHANGED','HOLD').astype(object)
    for l,r in intervals:
        a={}
        for i in (l,r):
            j=int(np.argmin(np.where(np.isfinite(h[i]),np.abs(h[i]-orig[i]),np.inf))) if np.isfinite(orig[i]) else 0
            if np.isfinite(orig[i]) and abs(h[i,j]-orig[i])<=.05 and s[i,j]>=.5: a[i-l]=j
        path=solve(h[l:r+1],s[l:r+1],a) if len(a)==2 else None
        if path is None: out[l+1:r]=np.nan;status[l+1:r]='HOLD'
        else: out[l+1:r]=h[np.arange(l+1,r),path[1:-1]];status[l+1:r]='REVIEW_CANDIDATE'
    return out,status

def guarded(h,s,o,iv):
    n=len(o); closed=[]; opened=[]
    for l,r in iv:
        z=slice(r,r+3)
        valid=r+3<=n and np.all(np.isfinite(o[z])) and np.all(abs(h[z,0]-o[z])<=.05) and np.all(s[z,0]>=.5) and np.all(o[z]>=o[l]-.1)
        (closed if valid else opened).append((l,r))
    v,t=apply(h,s,o,closed)
    for l,r in opened:
        v[l+1:]=np.nan;t[l+1:]='HOLD'
    return v,t

def protected_review(d):
    h,s,o,iv=plan(d)
    v,t=guarded(h,s,o,iv)
    for l,r in iv:
        if l<1 or l+1>=len(o): continue
        if (np.isfinite(o[l-1:l+2]).all() and o[l]-o[l-1]>.1
                and abs(o[l+1]-o[l-1])<=.1):
            v[l:r+1]=np.nan; t[l:r+1]='HOLD'
    return v,t


# RC5.3: reconsider both sides of a residual drop using image candidates.
_rc52_review = protected_review

def protected_review(d):
    v,t=_rc52_review(d)
    h,s,o,_=plan(d)
    ids=np.flatnonzero(np.isfinite(o))
    residual=np.flatnonzero(np.diff(o[ids]) < -.1)
    cumulative = np.any(np.maximum.accumulate(o[ids])-o[ids] > .1+1e-8) if len(ids) else False
    if len(residual) or cumulative:
        # A sustained false initial plateau must not become a fixed anchor.
        # Search the complete candidate trajectory from the initial reference.
        p=solve(h,s,{0:0})
        if p is None and len(residual) and np.any(~np.isfinite(v)):
            v[1:]=np.nan
            t[1:]='HOLD'
        if p is not None:
            candidate=h[np.arange(len(o)),p]
            valid=np.isfinite(candidate)
            # Do not replace a successful local review unnecessarily.
            vi=np.flatnonzero(np.isfinite(v))
            candidate_ok = np.all(np.maximum.accumulate(candidate)-candidate <= .1+1e-8)
            if candidate_ok and (cumulative or np.any(np.diff(v[vi]) < -.1) or np.any(~np.isfinite(v))):
                v=candidate.copy()
                t=np.where(np.isfinite(o)&np.isclose(o,v,atol=1e-8,rtol=0),'UNCHANGED','REVIEW_CANDIDATE').astype(object)
    ids=np.flatnonzero(np.isfinite(v))
    if np.any(np.diff(v[ids]) < -.1):
        v[1:]=np.nan
        t[1:]='HOLD'
    return v,t

# Final cumulative-retreat gate: retain only observations within tolerance
# of the highest previously retained observation. Never clamp or interpolate.
_rc53_local_review = protected_review

def protected_review(d):
    v,t=_rc53_local_review(d)
    peak=-np.inf
    for i,x in enumerate(v):
        if not np.isfinite(x):
            continue
        if peak-x > .1+1e-8:
            v[i]=np.nan
            t[i]='HOLD'
        else:
            peak=max(peak,x)
    return v,t

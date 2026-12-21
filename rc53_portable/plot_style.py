"""Presentation-only sampling. Never modify or interpolate measurement data."""
import numpy as np

MAX_PLOT_POINTS=80

def select_plot_points(times, heights, limit=MAX_PLOT_POINTS):
    """Select up to limit actual paired observations, including first and last."""
    t=np.asarray(times,dtype=float)
    h=np.asarray(heights,dtype=float)
    if t.ndim!=1 or h.shape!=t.shape or limit<2:
        raise ValueError("Invalid plot input")
    indices=np.flatnonzero(np.isfinite(t)&np.isfinite(h))
    if len(indices)>limit:
        indices=indices[np.linspace(0,len(indices)-1,limit,dtype=int)]
    return t[indices],h[indices]

def gap_limit_seconds(times):
    t=np.asarray(times,dtype=float)
    steps=np.diff(t)
    steps=steps[np.isfinite(steps)&(steps>0)]
    dt=float(np.median(steps)) if len(steps) else 0.
    return max(.25,3*dt)


def segmented_plot_points(times,heights,limit=MAX_PLOT_POINTS,*,average=False):
    """Insert line breaks at long gaps in the original (not sampled) data."""
    t=np.asarray(times,dtype=float);h=np.asarray(heights,dtype=float)
    x,y=select_plot_points(t,h,limit)
    observed=t[np.isfinite(t)&np.isfinite(h)]
    if not len(x):
        return x,y
    gap_limit=gap_limit_seconds(t)
    if average:
        # A sub-marker-interval interruption is visually indistinguishable
        # at the reduced plot resolution; keep it in CSV and QA, not as a
        # disconnected marker. Longer gaps still break the line.
        finite=t[np.isfinite(t)]
        if len(finite)>1:
            gap_limit=max(gap_limit,(finite[-1]-finite[0])/(limit-1))
    breaks=observed[1:][np.diff(observed)>gap_limit+1e-9]
    segment=np.searchsorted(breaks,x,side="right")
    insert=np.flatnonzero(np.diff(segment)!=0)+1
    return np.insert(x,insert,np.nan),np.insert(y,insert,np.nan)


def plot_curves(path,curves,*,average=False):
    """Connected markers show selected observations, not reconstructed frames."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    curves=list(curves)
    fig,ax=plt.subplots(figsize=(10,6))
    try:
        for name,t,h in curves:
            x,y=segmented_plot_points(t,h,average=average)
            if len(x):
                ax.plot(x,y,marker="o",markersize=3.0,linewidth=1.2,label=name)
        ax.set(xlabel="Time, s",ylabel="Capillary rise, mm")
        endpoints=[float(np.max(np.asarray(t)[np.isfinite(t)])) for _,t,_ in curves if np.any(np.isfinite(t))]
        if endpoints and max(endpoints)>0:
            ax.set_xlim(0,max(endpoints))
        ax.grid(True,alpha=.25)
        if len(curves)>1 and ax.lines:
            ax.legend()
        fig.tight_layout()
        fig.savefig(path,dpi=180)
    finally:
        plt.close(fig)

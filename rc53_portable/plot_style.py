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

def plot_curves(path,curves):
    """Connected markers show selected observations, not reconstructed frames."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    curves=list(curves)
    fig,ax=plt.subplots(figsize=(10,6))
    try:
        for name,t,h in curves:
            x,y=select_plot_points(t,h)
            if len(x):
                ax.plot(x,y,marker="o",markersize=3.0,linewidth=1.2,label=name)
        ax.set(xlabel="Time, s",ylabel="Capillary rise, mm")
        ax.grid(True,alpha=.25)
        if len(curves)>1 and ax.lines:
            ax.legend()
        fig.tight_layout()
        fig.savefig(path,dpi=180)
    finally:
        plt.close(fig)

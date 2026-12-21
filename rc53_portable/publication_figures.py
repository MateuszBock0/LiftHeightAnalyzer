"""Publication-only rendering; no reconstructed measurements or CSV edits."""
from pathlib import Path
import numpy as np
from plot_style import gap_limit_seconds

COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000")

def publication_points(t, h):
    t, h = np.asarray(t, float), np.asarray(h, float)
    keep = np.isfinite(t) & np.isfinite(h)
    x, y = t[keep], h[keep]
    gaps = np.flatnonzero(np.diff(x) > gap_limit_seconds(t) + 1e-9)
    return x, y, gaps

def publication_plot(path, curves, *, spread=None):
    """Actual finite observations; long missing intervals bridged by dashed lines."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    curves = list(curves)
    with plt.rc_context({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "font.size": 9, "axes.labelsize": 10, "legend.fontsize": 8,
        "axes.linewidth": .8, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.facecolor": "white",
    }):
        fig, ax = plt.subplots(figsize=(6.7, 3.9) if len(curves)>1 else (3.55, 2.65), layout="constrained")
        try:
            handles=[]; has_gap=False
            for i,(name,t,h) in enumerate(curves):
                x,y,gaps=publication_points(t,h)
                if not len(x):
                    continue
                color=COLORS[i%len(COLORS)]
                handles.append(Line2D([],[],color=color,lw=1.25,label=name))
                for j, (xx,yy) in enumerate(zip(np.split(x,gaps+1),np.split(y,gaps+1))):
                    ax.plot(xx,yy,color=color,lw=1.25,marker="." if len(xx)==1 else None,ms=2)
                for k in gaps:
                    has_gap=True
                    ax.plot(x[k:k+2],y[k:k+2],color=color,lw=.9,ls=(0,(3,2)))
                if spread is not None and i==0:
                    t0=np.asarray(t,float); h0=np.asarray(h,float); sd=np.asarray(spread,float)
                    ax.fill_between(t0,h0-sd,h0+sd,where=np.isfinite(h0)&np.isfinite(sd),color=color,alpha=.16,linewidth=0)
            ax.set(xlabel="Time (s)",ylabel="Capillary rise (mm)",xlim=(0,None),ylim=(0,None))
            ax.spines[["top","right"]].set_visible(False)
            if spread is not None:
                from matplotlib.patches import Patch
                handles.append(Patch(facecolor=COLORS[0],alpha=.16,label="Mean ± SD (population)"))
            if has_gap:
                handles.append(Line2D([],[],color="#555555",lw=.9,ls="--",label="Gap (visual connection)"))
            if handles and (len(curves)>1 or has_gap or spread is not None):
                ax.legend(handles=handles,frameon=False,loc="best")
            for ext in ("png","pdf","svg"):
                fig.savefig(path.with_suffix("."+ext),dpi=600 if ext=="png" else 300)
        finally:
            plt.close(fig)

def write_guide(folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    (folder/"README.txt").write_text(
        "Publication figures (provisional; verify against video before publication).\n"
        "PNG: 600 dpi. PDF/SVG: vector. Serif font, SI axis labels, colourblind-friendly palette.\n"
        "Curves join actual valid observations only; dashed links identify missing intervals "
        "longer than max(0.25 s, 3 median frame intervals). No extrapolation, interpolation in "
        "CSV, smoothing or fabricated measurements. Short missing intervals are visually linked.\n"
        "Group averages retain complete-case fixed cohorts; SD uses population convention (ddof=0). "
        "See summary.json for QA flags and aggregation status. A comparison may contain only successful "
        "recordings if others failed; no average is generated for incomplete cohorts.\n"
        "For manuscript captions disclose that dashed lines only connect observations across gaps.\n",
        encoding="utf-8")

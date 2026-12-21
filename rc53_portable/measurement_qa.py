"""Read-only trajectory QA on original observations."""
import numpy as np
from plot_style import gap_limit_seconds

def measurement_quality(t,h):
    """Informational QA only; never change accepted observations."""
    valid=np.isfinite(h)
    total=len(h)
    count=int(valid.sum())
    runs=np.diff(np.r_[False,~valid,False].astype(np.int8))
    starts=np.flatnonzero(runs==1);ends=np.flatnonzero(runs==-1)
    longest=int(max(ends-starts,default=0))
    dt=float(np.median(np.diff(t))) if len(t)>1 else 0.
    gap_seconds=longest*dt
    flags=[]
    if (count/total if total else 0.)<.80:
        flags.append("LOW_COVERAGE")
    # Include missing leading/trailing frames in the recording-quality audit.
    if gap_seconds>gap_limit_seconds(t):
        flags.append("LONG_MISSING_INTERVAL")
    # A monotone sequence can still contain a false optical lock followed by
    # a large advance. Flag candidates for review, never modify measurements.
    idx=np.flatnonzero(valid)
    jumps=[]
    for a,b in zip(idx[:-1],idx[1:]):
        elapsed=float(t[b]-t[a])
        advance=float(h[b]-h[a])
        if t[a]>=2.0 and 0<elapsed<=.25 and advance>=2.0:
            jumps.append(dict(from_frame=int(a),to_frame=int(b),
                              from_time_s=float(t[a]),to_time_s=float(t[b]),
                              advance_mm=advance,elapsed_s=elapsed))
    if jumps:
        flags.append("ABRUPT_ADVANCE_REVIEW")
    return dict(abrupt_advances=jumps,coverage_fraction=count/total if total else 0.,longest_missing_frames=longest,
                longest_missing_seconds=gap_seconds,
                first_valid_time_s=float(t[valid][0]) if count else None,
                last_valid_time_s=float(t[valid][-1]) if count else None,
                qa_flags=flags)




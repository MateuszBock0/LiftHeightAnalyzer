"""Conservative whole-recording fallback selection; experimental thresholds."""
import numpy as np
from measurement_qa import measurement_quality

def choose_chromatic(times, baseline, chromatic):
    t=np.asarray(times,float); a=np.asarray(baseline,float); b=np.asarray(chromatic,float)
    if t.ndim!=1 or a.shape!=t.shape or b.shape!=t.shape:
        raise ValueError("Both results must use the same frame timeline")
    qa=measurement_quality(t,a); qb=measurement_quality(t,b)
    trigger=bool(set(qa['qa_flags']) & {'ABRUPT_ADVANCE_REVIEW','LOW_COVERAGE'})
    reasons=[]
    if not trigger: reasons.append('BASELINE_NO_RECOVERY_TRIGGER')
    # Removing a flagged abrupt advance takes priority over an arbitrary
    # coverage gain, but must not sacrifice coverage or bypass other gates.
    removes_abrupt=('ABRUPT_ADVANCE_REVIEW' in qa['qa_flags'] and
                    'ABRUPT_ADVANCE_REVIEW' not in qb['qa_flags'])
    min_gain=0.0 if removes_abrupt else .03
    if qb['coverage_fraction']-qa['coverage_fraction']<min_gain:
        reasons.append('INSUFFICIENT_COVERAGE_IMPROVEMENT')
    if qb['longest_missing_seconds']>qa['longest_missing_seconds']*.75: reasons.append('INSUFFICIENT_GAP_IMPROVEMENT')
    if 'ABRUPT_ADVANCE_REVIEW' in qb['qa_flags']: reasons.append('RECOVERY_HAS_ABRUPT_ADVANCE')
    av=np.flatnonzero(np.isfinite(a)); bv=np.flatnonzero(np.isfinite(b))
    if not len(av) or not len(bv):reasons.append('MISSING_ENDPOINT')
    elif abs(t[av[-1]]-t[bv[-1]])>1.0 or abs(a[av[-1]]-b[bv[-1]])>1.0:reasons.append('ENDPOINT_DISAGREEMENT')
    return dict(use_chromatic=not reasons,reasons=reasons,baseline_quality=qa,chromatic_quality=qb,coverage_gain_required=min_gain,removes_abrupt_advance=removes_abrupt)

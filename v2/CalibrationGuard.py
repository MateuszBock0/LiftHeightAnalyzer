import math

def validate_zero(zero, reference=None, tolerance_px=2.0):
    """Reference must be independently identified physical ruler zero."""
    if reference is None:
        return 'HOLD_ZERO_UNVERIFIED'
    for key in ('left_y','right_y'):
        if key not in reference or key not in zero:
            return 'HOLD_ZERO_UNVERIFIED'
        a,b=float(zero[key]),float(reference[key])
        if not math.isfinite(a) or not math.isfinite(b):
            return 'HOLD_ZERO_UNVERIFIED'
        if abs(a-b)>tolerance_px:
            return 'HOLD_ZERO_MISMATCH'
    return 'ZERO_VERIFIED'

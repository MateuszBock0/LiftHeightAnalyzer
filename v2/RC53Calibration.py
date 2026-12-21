import math

def validate_scale(scale):
    rows=sorted((dict(q) for q in scale),key=lambda q:q['value'],reverse=True)
    if [q['value'] for q in rows]!=list(range(75,-1,-5)):
        raise ValueError('Expected exactly 16 major levels from 75 to 0 mm')
    for key in ('left_y','right_y'):
        ys=[float(q[key]) for q in rows]
        if not all(math.isfinite(y) for y in ys) or any(b<=a for a,b in zip(ys,ys[1:])):
            raise ValueError('Invalid ruler coordinates')
    return rows

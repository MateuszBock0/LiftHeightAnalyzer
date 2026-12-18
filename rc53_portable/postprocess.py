def validate_rows(rows):
    """Reject isolated excursions, then enforce nondecreasing observed heights."""
    out=[dict(r) for r in rows]
    valid=[i for i,r in enumerate(rows) if r['height_mm'] is not None]
    for a,b,c in zip(valid,valid[1:],valid[2:]):
        if c-a>4: continue
        x,y,z=[rows[i]['height_mm'] for i in (a,b,c)]
        if abs(x-z)<=.25 and abs(y-x)>.5 and abs(y-z)>.5:
            out[b]['height_mm']=None
            out[b]['status']='INVALID_POST'
    last=None
    for r in out:
        h=r['height_mm']
        if h is None: continue
        if last is not None and h<last:
            r['height_mm']=None
            r['status']='INVALID_POST'
        else: last=h
    return out

"""Non-destructive, direction-neutral temporal review. Flags are not measurements."""
def review(rows, threshold=2):
    out=[dict(r, original_y=r['aligned_y'], review_status='HOLD' if r['aligned_y'] is None else 'UNCHANGED') for r in rows]
    for i in range(1,len(out)):
        a,b=out[i-1]['original_y'],out[i]['original_y']
        if a is not None and b is not None and abs(b-a)>threshold:
            out[i]['review_status']='REVIEW_JUMP'
    return out

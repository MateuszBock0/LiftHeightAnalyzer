"""Verify source hashes and optionally compare internal measurement CSVs to RC1."""
import argparse, hashlib, json, zipfile
from pathlib import Path
P=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
def main():
    p=argparse.ArgumentParser(); p.add_argument('archive',nargs='*',type=Path); a=p.parse_args()
    bad=[]
    for n,h in json.loads((P/'manifest.json').read_text()).items():
        ok=(P/n).is_file() and sha((P/n).read_bytes())==h
        print('PASS' if ok else 'FAIL',n)
        if not ok: bad.append(n)
    expected=json.loads((P/'regression_reference.json').read_text()); seen=set()
    for path in a.archive:
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                q=Path(n)
                if len(q.parts)!=3 or q.name not in expected: continue
                ok=sha(z.read(n))==expected[q.name]; seen.add(q.name)
                print('PASS' if ok else 'FAIL',q.name)
                if not ok: bad.append(q.name)
    if a.archive:
        print('Reference CSVs checked:',len(seen),'/',len(expected))
        print('Not checked:', ', '.join(sorted(set(expected)-seen)) or 'none')
        if not seen: bad.append('no matching internal CSVs')
    return int(bool(bad))
if __name__=='__main__': raise SystemExit(main())

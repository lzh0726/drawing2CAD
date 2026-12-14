"""Separate coverage from accuracy of one-cut proposals. This bound never reads a target grid."""
from pathlib import Path
import json,os
import numpy as np
from bench_manifest import RUN,read,digest,write

OUT=RUN/'iteration2/slot_screen'


def bounds(a,box):
    if box is None:return 0.
    assert len(box)==6 and sum((i==0 and j==32) for i,j in zip(box[:3],box[3:]))==1
    assert all(0<=i<j<=32 and j-i>=2 for i,j in zip(box[:3],box[3:]))
    slab=tuple(slice(i,j) for i,j in zip(box[:3],box[3:]))
    d=float(a[slab].sum()/a.sum())
    assert .01-1.e-6<=d<=.30+1.e-6
    return d


def run():
    from iter36_confirm import NEW,OUT as D
    from iter5_pairs import NFIT,OUT as P
    assert digest(NEW)==read(D/'report.json')['grid']['grid']
    assert digest(P/'neighbors.json')==read(P/'report.json')['neighbors']
    candidates=dict((v[0],v[1]) for v in read(P/'neighbors.json')[:NFIT])
    data=read(OUT/'blind.json')
    assert data['protocol']==digest(OUT/'protocol.json')
    grids=np.load(NEW,mmap_mode='r',allow_pickle=False)
    arm=['visible','predicted','permuted']
    rows=data['rows']
    assert len(rows)==len(set(r['q'] for r in rows))==7714
    v=[]
    for r in rows:
        j=r['candidate']
        assert candidates[r['q']]==j and r['q']!=j
        a=grids[j]
        v.append([bounds(a,r[k]) for k in arm])
    results={}
    for k,f in zip(arm,np.array(v).T):
        take=f>0
        results[k]=dict(changed=int(take.sum()),fraction=float(take.mean()),
            mean_removed_if_changed=float(f[take].mean()) if take.any() else None,
            max_average_gain=float(f.mean()),can_exclude=bool(f.mean()<.010))
    record=dict(n=len(rows),source=digest(OUT/'blind.json'),script=digest(Path(__file__)),status='completed',
                scope='Fixed-grid soft IoU only. Absence of cut counted zero. Does not bound OCCT.',arms=results)
    path=OUT.parent/'slot_bound/report.json'
    write(path,json.dumps(record,allow_nan=False,sort_keys=True).encode(),immutable=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    run()

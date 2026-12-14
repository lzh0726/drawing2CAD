"""Training-side check of sensitivity to axis orientation. No choices for official evaluation."""
from pathlib import Path
from itertools import permutations,product
import numpy as np
from bench_manifest import digest, read
from iter17_screen import OUT, summary, evidence, volume, affinity, pin


def poses():
    for p in permutations(range(3)):
        flips=sum(a>b for i,a in enumerate(p) for b in p[i+1:])
        for s in product((1,-1),repeat=3):
            if (-1)**flips*np.prod(s)==1:yield p,s


def aligned(a,b,va,vb):
    # Precompute 18 possible pairs of axes/reflections. Each pose is one proper rotation.
    score=np.empty((*vb.shape,3,3,2))
    for k in range(3):
        for sign,vec in enumerate((b,b[...,::-1])):
            score[:,:,k,:,sign]=affinity(a[:,:,k:k+1],vec,va,vb)
    best=np.zeros_like(vb)
    for p,s in poses():
        candidate=np.minimum.reduce([score[:,:,j,p[j],int(s[j]<0)] for j in range(3)])
        np.maximum(best,candidate,out=best)
    return best


def assess():
    report=read(OUT/'report.json')
    assert report['gallery']==digest(OUT/'gallery.npy')
    _,_,geo,pairs,y=evidence()
    x=np.load(OUT/'gallery.npy',allow_pickle=False)[pairs]
    v=np.exp(volume.log_volume(geo))[pairs]
    ok=np.isfinite(x).all((1,2,3))
    a,b=x[ok,:1],x[ok,1:]
    va,vb=v[ok,:1],v[ok,1:]
    base=np.minimum(v[:,:1],v[:,1:])/np.maximum(v[:,:1],v[:,1:])
    fixed=base.copy()
    proper=base.copy()
    fixed[ok]=affinity(a,b,va,vb).min(2)
    proper[ok]=aligned(a,b,va,vb)
    assert np.all(fixed<=proper+1.e-8) and np.all(proper<=base+1.e-8)
    old,xyz,rot=[y[np.arange(len(y)),t.argmax(1)] for t in (base,fixed,proper)]
    assert abs(xyz.mean()-report['known']['new'])<1.e-10
    info=dict(screen=digest(OUT/'report.json'),script=digest(Path(__file__)),n=len(y),
        compared_to_volume=summary(old,rot),compared_to_fixed=summary(xyz,rot),
        changed=int((fixed.argmax(1)!=proper.argmax(1)).sum()),criterion='diagnostic only, no replacement of registered selector')
    pin(OUT/'orientation.json',info)
    print(info)


if __name__=='__main__':
    assess()

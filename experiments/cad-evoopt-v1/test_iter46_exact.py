"""Use direct voxel edits as a reference. No external data or files."""
from itertools import product
from time import perf_counter
import numpy as np
from iter46_exact import optimum


def iou(a,b):
    union=np.maximum(a,b).sum(dtype=float)
    return np.minimum(a,b).sum(dtype=float)/union if union else 0.


def edited(a,box):
    v=a.copy()
    v[tuple(slice(i,j) for i,j in zip(box[:3],box[3:]))]=0
    return v


def naive(a,b):
    n=len(a)
    intervals=[(i,j) for i in range(n) for j in range(i+2,n+1) if j-i<n]
    best=iou(a,b)
    total=a.sum(dtype=float)
    for axis in range(3):
        for u,v in product(intervals,repeat=2):
            spans=[u,v]
            spans.insert(axis,(0,n))
            cut=a.copy()
            cut[tuple(slice(*p) for p in spans)]=0
            removed=total-cut.sum(dtype=float)
            if .01*total<=removed<=.30*total:
                best=max(best,iou(cut,b))
    return best


def verify(a,b):
    box,s0,s1=optimum(a,b)
    assert s1>=s0 and abs(s0-iou(a,b))<1.e-12
    if box is None:
        assert s0==s1
    else:
        n=len(a)
        assert all(type(x) is int for x in box)
        lengths=[j-i for i,j in zip(box[:3],box[3:])]
        assert lengths.count(n)==1 and min(lengths)>=2
        assert all(0<=i<j<=n for i,j in zip(box[:3],box[3:]))
        cut=edited(a,box)
        ratio=1-cut.sum(dtype=float)/a.sum(dtype=float)
        assert .01-1.e-12<=ratio<=.3+1.e-12
        assert s1>s0 and abs(iou(cut,b)-s1)<1.e-12
    return box,s1


def check():
    rng=np.random.default_rng(42)
    for n in range(2,9):
        for kind in range(6):
            a=rng.random((n,n,n),dtype=np.float32)
            a[a<.15]=0
            b=rng.random(a.shape)
            if kind%2:
                b[:,:,:n//2]*=.1
            _,score=verify(a,b)
            assert abs(score-naive(a,b))<1.e-12
    a=np.ones((8,8,8))
    z=np.zeros_like(a)
    for left,right in ((z,a),(a,z),(a,a),(z,z),(a,.5*a)):
        assert verify(left,right)[0] is None
    # Original IoU is 1/3. Cutting the 1/4-supported band ties exactly.
    a=np.ones((6,6,6))
    b=.375*a
    b[:2]=.25
    assert verify(a,b)[0] is None
    b[:2]-=1.e-13
    assert verify(a,b)[0] is not None
    a=np.ones((8,8,8))
    # A full-face crop, and a one-cell-wide cut, are both forbidden.
    for box in [(0,0,0,8,2,8),(0,3,0,1,7,8)]:
        assert verify(a,edited(a,box))[1]<1.
    # The exact cuts touch the edge and remove 1%, 30% and 12.5%, respectively.
    for n,box in [(20,(0,0,18,20,2,20)),(10,(1,0,4,6,10,10)),(8,(6,0,0,8,4,8))]:
        a=np.ones((n,n,n))
        chosen,score=verify(a,edited(a,box))
        assert chosen==box and abs(score-1)<1.e-12
    for n,box in [(21,(0,0,0,2,2,21)),(10,(0,0,0,7,5,10))]:
        a=np.ones((n,n,n))
        assert verify(a,edited(a,box))[1]<1.
    print('exact through-cut checks passed')


if __name__=='__main__':
    check()
    rng=np.random.default_rng(43)
    a=rng.random((32,32,32))
    b=rng.random(a.shape)
    verify(a,b)
    start=perf_counter()
    for _ in range(100):optimum(a,b)
    print('N=32 warm ms/case',round((perf_counter()-start)*10,3))

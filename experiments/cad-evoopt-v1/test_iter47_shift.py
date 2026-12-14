"""Independent small-grid enumeration and synthetic internal steps."""
from time import perf_counter
import numpy as np
from iter47_shift import optimum,edit


def iou(a,b):
    u=np.maximum(a,b).sum(dtype=float)
    return np.minimum(a,b).sum(dtype=float)/u if u else 0.


def trial(a,box):
    axis,sign,l,r,d=box
    n=len(a)
    assert axis in range(3) and sign in (-1,1)
    assert 1<=l<r<n and 1<=d<=min(3,r-l)
    order=list(range(n))[::sign]
    plane=lambda i:np.take(a,order[i],axis=axis)
    stable=l>=2 and iou(plane(l-1),plane(l-2))>=.97
    stable=stable and all(iou(plane(i),plane(r))>=.97 for i in range(r-d,r))
    indices=order.copy()
    for i in range(l,r):indices[i]=order[max(i-d,l-1)]
    return np.take(a,indices[::sign],axis=axis),stable


def verify(a,b):
    n=len(a)
    before=iou(a,b)
    scores=[before,before]
    for axis in range(3):
        for sign in (1,-1):
            for l in range(1,n-1):
                for r in range(l+1,n):
                    for d in range(1,min(3,r-l)+1):
                        v,stable=trial(a,(axis,sign,l,r,d))
                        s=iou(v,b)
                        scores[0]=max(scores[0],s)
                        if stable:scores[1]=max(scores[1],s)
    result=optimum(a,b)
    for k,(box,old,new) in enumerate(result):
        assert abs(old-before)<1.e-12 and abs(new-scores[k])<1.e-12 and new>=old
        v=edit(a,box)
        assert not np.shares_memory(a,v)
        if box is None:assert old==new
        else:
            assert all(type(i) is int for i in box)
            target,stable=trial(a,box)
            assert np.array_equal(v,target) and (not k or stable)
            assert new>old and abs(iou(v,b)-new)<1.e-12
    return result


def check():
    rng=np.random.default_rng(42)
    for n in range(2,9):
        for k in range(6):
            a=rng.random((n,n,n))
            if k%2:a[1::2]=a[:n-1:2]
            if k>=4:a=(a>.6).astype(float)
            b=rng.random(a.shape)
            verify(a,b)
    a=np.zeros((9,9,9))
    a[:,1:8,1:3]=1
    a[:3,1:8,3:6]=1
    for axis in range(3):
        for sign in (-1,1):
            x=np.moveaxis(a[::sign],0,axis)
            b=a.copy()
            b[3:6,1:8,3:6]=1
            b=np.moveaxis(b[::sign],0,axis)
            for box,old,new in verify(x,b):
                assert box[:2]==(axis,sign) and box[-1]==3 and new==1.
                for start,end in zip(np.nonzero(x),np.nonzero(b)):
                    assert (start.min(),start.max())==(end.min(),end.max())
    # A moving interior rib and both stable end bands.
    a[0:3,1:8,3:6]=0
    a[2:4,2:6,3:5]=1
    b=a.copy()
    b[2:4,2:6,3:5]=0
    b[4:6,2:6,3:5]=1
    assert verify(a,b)[1][2]==1.
    # A single occupied layer can move even from initially disjoint supports.
    z=np.zeros((5,5,5))
    a=z.copy()
    a[1,1,1]=1
    b=z.copy()
    b[2,1,1]=1
    assert verify(a,b)==(((0,1,1,3,1),0.,1.),(None,0.,0.))
    for x,y in ((a,z),(z,b),(a,a),(z,z),(z+1,z+.5)):
        assert all(t[0] is None for t in verify(x,y))
    # Exactly 97/100 overlap in the left and both discarded end sections.
    for offset in (0,1):
        a=np.ones((10,10,10))
        a[0,0,:3+offset]=0
        a[2:]=.5
        a[2:4,0,:3]=0
        b=edit(a,(0,1,2,4,2))
        free,stable=verify(a,b)
        assert free[2]==1. and (stable[2]==1.)==(offset==0)
    print('internal shift checks passed')


if __name__=='__main__':
    check()
    rng=np.random.default_rng(43)
    a,b=rng.random((2,32,32,32))
    optimum(a,b)
    start=perf_counter()
    for _ in range(100):optimum(a,b)
    print('N=32 warm ms/case',round((perf_counter()-start)*10,3))

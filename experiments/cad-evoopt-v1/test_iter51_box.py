"""Compare the prefix search against literal edits on identical search intervals."""
from itertools import combinations,product
from time import perf_counter
import numpy as np
from iter51_box import edit,optimize


def score(a,h):
    union=np.maximum(a,h).sum()
    return np.minimum(a,h).sum()/union if union else 0.


def naive(a,h,add):
    coords=np.nonzero(a)
    limits=[(x.min(),x.max()+1) for x in coords]
    best=-1.
    chosen=[((l+r-2)//2,(l+r-2)//2+2) for l,r in limits]
    for axis in [None,0,1,2,0,1,2]:
        options=[]
        for j,(l,r) in enumerate(limits):
            steps=list(range(l,r,3 if axis is None else 1))+[r]
            pairs=[(x,y) for x,y in combinations(steps,2) if y-x>=2]
            options.append(pairs if axis in (None,j) else [chosen[j]])
        for spans in product(*options):
            b=a.copy()
            b[tuple(slice(x,y) for x,y in spans)]=int(add)
            change=abs(b-a).sum()/a.sum()
            if .01-1.e-13<=change<=.30+1.e-13 and score(b,h)>best+1.e-14:
                best=score(b,h)
                chosen=spans
    return max(best,score(a,h))


def check():
    a=np.zeros((16,)*3)
    a[1:13,2:14,3:15]=1
    h=a.copy()
    h[3:6,6:9,10:15]=0
    for source,target,add in [(a,h,False),(h,a,True)]:
        box,old,new=optimize(source,target,add)
        # Adding over already occupied cells can give the same shape with a wider box.
        assert new==1. and old==score(a,h)
        if not add:assert box==(3,6,10,6,9,15)
        assert np.array_equal(edit(source,box,add),target)
        assert optimize(source,target,not add)[0] is None
    for v in [a,a*0,a[:2],a[:1]]:
        assert optimize(v,v,True)[0] is None and edit(v,None,True) is not v
    # Material thresholds include both endpoints.
    for side,extent in [(10,(2,5,1)),(10,(5,6,10))]:
        x=np.ones((side,)*3)
        t=x.copy()
        t[:extent[0],:extent[1],:extent[2]]=0
        if extent[-1]==1:assert optimize(x,t,False)[2]<1.
        else:assert optimize(x,t,False)[2]==1.
    x=np.ones((10,10,8))
    t=x.copy()
    t[:2,:2,:2]=0
    assert optimize(x,t,False)[2]==1.
    rng=np.random.default_rng(51)
    for n in range(3,10):
        for _ in range(3):
            a,h=rng.random((2,n,n,n))
            for add in (False,True):
                box,old,new=optimize(a,h,add)
                b=edit(a,box,add)
                assert old==score(a,h) and new==score(b,h)
                assert abs(new-naive(a,h,add))<1.e-12
                if box:
                    assert .01<=abs(b-a).sum()/a.sum()<=.30 and new>old
    print('local cuboid checks passed')


if __name__=='__main__':
    check()
    a,h=np.random.default_rng(51).random((2,32,32,32))
    start=perf_counter()
    for i in range(100):optimize(a,h,bool(i%2))
    print('32^3 warm ms per edit',round((perf_counter()-start)*10,3))

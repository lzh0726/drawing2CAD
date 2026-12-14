"""Find a rectangular through cut maximizing the smaller of two predicted IoU gains."""
import numpy as np
from numba import njit
from iter45_screen import edit


@njit(nogil=True)
def search(table,c,u,s,t,low,high):
    n=table.shape[1]-1
    best=0.
    chosen=(-1,0,0,0,0)
    for k in range(3):
        a=table[k]
        for x in range(n-1):
            for i in range(x+2,min(n+1,x+n)):
                for y in range(n-1):
                    d0=a[i,y,0]-a[x,y,0]
                    dp=a[i,y,1]-a[x,y,1]
                    dq=a[i,y,2]-a[x,y,2]
                    for j in range(y+2,min(n+1,y+n)):
                        d=a[i,j,0]-a[x,j,0]-d0
                        if d>high:break
                        if d<low:continue
                        ep=a[i,j,1]-a[x,j,1]-dp
                        first=(c-ep)/(u-d+ep)-c/u
                        if first<=best:continue
                        eq=a[i,j,2]-a[x,j,2]-dq
                        gain=min(first,(s-eq)/(t-d+eq)-s/t)
                        if gain>best+1.e-13:
                            best=gain
                            chosen=(k,x,y,i,j)
    return chosen,best


def optimum(a,p,q,limit=.30):
    a,p,q=[np.asarray(m,dtype=float) for m in (a,p,q)]
    n=len(a)
    assert a.shape==p.shape==q.shape==(n,n,n)
    mass=a.sum()
    if mass<=0 or limit<.01:return None,0.
    b=np.minimum(a,p)
    h=np.minimum(a,q)
    c,s=b.sum(),h.sum()
    if min(c,s)<=0:return None,0.
    u,t=mass+p.sum()-c,mass+q.sum()-s
    tbl=np.zeros((3,n+1,n+1,3))
    for axis in range(3):
        for j,v in enumerate((a,b,h)):
            tbl[axis,1:,1:,j]=v.sum(axis=axis).cumsum(0).cumsum(1)
    (axis,x,y,i,j),gain=search(tbl,c,u,s,t,mass*(.01-1.e-12),mass*(limit+1.e-12))
    if axis<0:return None,0.
    lo=[x,y]
    hi=[i,j]
    lo.insert(axis,0)
    hi.insert(axis,n)
    return tuple(lo+hi),float(gain)


def check():
    from itertools import product
    from test_iter46_exact import iou,edited
    rng=np.random.default_rng(42)
    for trial in range(32):
        n=4+trial%4
        a,p,q=rng.random((3,n,n,n))
        if trial%2==0:p[:2,:2,:]=q[:2,:2,:]=0.
        limit=[.10,.30][trial%2]
        before=[iou(a,h) for h in (p,q)]
        def score(v):
            return min(iou(v,h)-b for h,b in zip((p,q),before))
        spans=[(x,y) for x in range(n) for y in range(x+2,min(x+n,n+1))]
        best=0.
        for axis,u,w in product(range(3),spans,spans):
            lo,hi=map(list,zip(u,w))
            lo.insert(axis,0)
            hi.insert(axis,n)
            b=edited(a,lo+hi)
            if .01-1.e-12<=1-b.sum()/a.sum()<=limit+1.e-12:
                best=max(best,score(b))
        spec,g=optimum(a,p,q,limit)
        assert abs(best-g)<1.e-10
        if spec is not None:assert abs(score(edit(a,spec))-g)<1.e-10
    a=np.ones((16,)*3)
    x=edit(a,[1,1,0,6,6,16])
    y=edit(a,[8,8,0,13,13,16])
    assert optimum(a,x,y)==(None,0.)
    p,q=[edit(t,[1,9,0,4,12,16]) for t in (x,y)]
    assert optimum(a,p,q)[0]==(1,9,0,4,12,16)
    assert optimum(a,p,q,.014)==(None,0.)
    assert optimum(a,a,p)==(None,0.)
    assert optimum(a*0,p,q)==(None,0.)

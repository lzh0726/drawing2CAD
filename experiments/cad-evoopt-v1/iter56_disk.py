"""Exhaustive through-hole search maximizing the weaker of two soft-IoU gains."""
import numpy as np
from numba import njit


def edit(a,spec):
    b=a.copy()
    if spec is not None:
        axis,u,v,r=spec
        x=np.arange(len(b))+.5
        inside=(x[:,None]-u)**2+(x[None,:]-v)**2<=r*r
        np.moveaxis(b,axis,-1)[inside]=0
    return b


@njit(nogil=True)
def _search(a,p,q,limit):
    n=len(a)
    # Per ray, accumulate material and its overlap with each prediction.
    tab=np.zeros((3,n,n+1,3),np.float64)
    for i in range(n):
        for j in range(n):
            for k in range(n):
                d=a[i,j,k]
                e=min(d,p[i,j,k])
                f=min(d,q[i,j,k])
                for axis in range(3):
                    x=j if axis==0 else i
                    y=j+1 if axis==2 else k+1
                    tab[axis,x,y,0]+=d
                    tab[axis,x,y,1]+=e
                    tab[axis,x,y,2]+=f
    for axis in range(3):
        for i in range(n):
            for j in range(n):
                for h in range(3):tab[axis,i,j+1,h]+=tab[axis,i,j,h]
    mass=tab[0,:,n,0].sum()
    cp,cq=tab[0,:,n,1].sum(),tab[0,:,n,2].sum()
    best=(-1,0.,0.,0)
    if min(cp,cq)<=0 or limit<.01:return best
    up,uq=mass+p.sum()-cp,mass+q.sum()-cq
    bp,bq=cp/up,cq/uq
    lo,hi=mass*(.01-1.e-14),mass*(limit+1.e-14)
    gain=0.
    reach=np.empty(n,np.int64)
    for r in range(1,n//2+1):
        for half in range(2):
            # Integer centers span 2r rows, half-grid centers span 2r+1.
            if 2*r+half>n:continue
            for row in range(2*r+half):
                dy=2*(row-r)+1-half
                reach[row]=(int(np.sqrt(4*r*r-dy*dy))+1-half)//2
            for axis in range(3):
                t=tab[axis]
                for i in range(r,n-r+1-half):
                    for j in range(r,n-r+1-half):
                        d=e=f=0.
                        for row in range(2*r+half):
                            x=i-r+row
                            left,right=j-reach[row],j+reach[row]+half
                            d+=t[x,right,0]-t[x,left,0]
                            e+=t[x,right,1]-t[x,left,1]
                            f+=t[x,right,2]-t[x,left,2]
                        if d<lo or d>hi:continue
                        g=min((cp-e)/(up-d+e)-bp,(cq-f)/(uq-d+f)-bq)
                        if g>gain:
                            gain=g
                            best=(axis,i+.5*half,j+.5*half,r)
    return best


def _iou(a,p):
    return float(np.minimum(a,p).sum()/np.maximum(a,p).sum())


def optimum(a,p,q,limit=.30):
    """Return ((axis,u,v,r), minimum gain) or (None,0.). Transverse axes stay ordered."""
    a,p,q=(np.asarray(x,dtype=np.float64) for x in (a,p,q))
    if a.ndim!=3 or a.shape!=(len(a),)*3 or not a.shape==p.shape==q.shape:
        raise ValueError('Expected equal cubic grids')
    spec=_search(a,p,q,float(limit))
    if spec[0]<0:return None,0.
    cut=edit(a,spec)
    gain=min(_iou(cut,h)-_iou(a,h) for h in (p,q))
    return (spec,gain) if gain>0 else (None,0.)


def check():
    rng=np.random.default_rng(42)
    for n in range(2,9):
        for limit in (.12,.30):
            a=rng.random((n,n,n))
            p,q=rng.random(a.shape),rng.random(a.shape)
            q[:n//2]*=.08
            p[:n//2]*=.05
            best=0.
            for r in range(1,n//2+1):
                for half in (0,.5):
                    centers=np.arange(r+half,n-r+.5)
                    for axis in range(3):
                        for u in centers:
                            for v in centers:
                                b=edit(a,(axis,u,v,r))
                                removed=1-b.sum()/a.sum()
                                if .01<=removed<=limit:
                                    best=max(best,min(_iou(b,h)-_iou(a,h) for h in (p,q)))
            spec,gain=optimum(a,p,q,limit)
            assert abs(gain-best)<1.e-12
            if spec is not None:assert .01<=1-edit(a,spec).sum()/a.sum()<=limit
    for axis in range(3):
        for n,u,v,r in [(20,1,19,1),(10,2.5,7.5,2)]:
            a=np.ones((n,n,n))
            spec=(axis,u,v,r)
            b=edit(a,spec)
            assert np.all(a==1) and (a-b).sum()==n*(4 if r==1 else 13)
            assert optimum(a,b,b)[0]==spec
            assert optimum(a,b,a)==(None,0.)
    a=np.ones((10,)*3)
    b=edit(a,(0,2.5,2.5,1))
    assert optimum(a,b,b,.05)[0]==(0,2.5,2.5,1)
    assert optimum(a,b,b,.049)[1]<.05
    assert optimum(a,b,b,.039)==(None,0.)
    a[:,4:,:]=0
    b=edit(a,(0,2,5,2))
    assert abs(optimum(a,b,b)[1]-.30)<1.e-12
    assert optimum(a,b,b,.299)[1]<.30
    assert optimum(a*0,a,a)==(None,0.)


if __name__=='__main__':
    check()

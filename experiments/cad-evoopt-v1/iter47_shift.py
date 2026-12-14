"""Move an interior feature along one axis, copying a section at the leading gap."""
import numpy as np
from numba import njit


def edit(a,box):
    out=a.copy()
    if box is not None:
        axis,sign,l,r,d=box
        src=np.moveaxis(a,axis,0)[::sign]
        dst=np.moveaxis(out,axis,0)[::sign]
        dst[l:l+d]=src[l-1]
        dst[l+d:r]=src[l:r-d]
    return out


@njit(nogil=True)
def _search(a,b,c,u):
    # Axis-major cubic grids flattened to rows of parallel sections.
    n=a.shape[1]
    delta=np.zeros((4,n,2))
    same=np.zeros((4,n),np.bool_)
    best=np.zeros((2,5),np.int64)
    num=np.full(2,c)
    den=np.full(2,u)
    for axis in range(3):
        for sign in (1,-1):
            x=a[axis,::sign]
            y=b[axis,::sign]
            for i in range(1,n):
                for d in range(1,min(3,i)+1):
                    gain=union=shared=total=0.
                    for j in range(n*n):
                        old,new,target=x[i,j],x[i-d,j],y[i,j]
                        gain+=min(new,target)-min(old,target)
                        union+=max(new,target)-max(old,target)
                        shared+=min(old,new)
                        total+=max(old,new)
                    delta[d,i,0]=gain
                    delta[d,i,1]=union
                    # Every discarded section must match the surviving section i.
                    same[d,i]=(d==1 or same[d-1,i]) and total>0 and shared>=.97*total
            for l in range(1,n-1):
                dc=du=0.
                for d in range(1,min(3,n-1-l)+1):
                    # Duplicate x[l-1] in the first d rows. Each further r adds
                    # exactly one section shifted by d, so no grid copy is needed.
                    dc+=delta[d,l+d-1,0]
                    du+=delta[d,l+d-1,1]
                    cn,un=c+dc,u+du
                    for r in range(l+d,n):
                        stable=l>=2 and same[1,l-1] and same[d,r]
                        for k in range(1+int(stable)):
                            if cn*den[k]>num[k]*un:
                                num[k],den[k]=cn,un
                                best[k,0],best[k,1]=axis,sign
                                best[k,2],best[k,3],best[k,4]=l,r,d
                        cn+=delta[d,r,0]
                        un+=delta[d,r,1]
    return best


def optimum(a,hint):
    """Return unrestricted and stable (box, original IoU, best IoU), r exclusive."""
    a,b=np.asarray(a,dtype=np.float64),np.asarray(hint,dtype=np.float64)
    n=len(a)
    if a.shape!=(n,n,n) or b.shape!=a.shape:raise ValueError('Expected equal cubic grids')
    c=float(np.minimum(a,b).sum())
    u=float(np.maximum(a,b).sum())
    before=c/u if u else 0.
    keep=(None,before,before)
    if n<3 or before==1. or not b.any():return keep,keep
    def rows(v):
        return np.stack([np.moveaxis(v,i,0) for i in range(3)]).reshape(3,n,n*n)
    def verify(choice):
        if not choice[1]:return keep
        box=tuple(map(int,choice))
        v=edit(a,box)
        after=float(np.minimum(v,b).sum()/np.maximum(v,b).sum())
        return (box,before,after) if after>before else keep
    free,stable=_search(rows(a),rows(b),c,u)
    return verify(free),verify(stable)

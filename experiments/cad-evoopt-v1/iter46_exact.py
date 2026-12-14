"""Exact soft IoU optimum over single axis-aligned rectangular through cuts."""
import numpy as np
from numba import njit


@njit(nogil=True)
def _search(occ,common,total,c,u):
    n=len(occ)
    # Sum each ray once, retaining both material and shared material.
    table=np.zeros((3,n+1,n+1,2),np.float64)
    for x in range(n):
        for y in range(n):
            for z in range(n):
                d,e=occ[x,y,z],common[x,y,z]
                table[0,y+1,z+1,0]+=d
                table[0,y+1,z+1,1]+=e
                table[1,x+1,z+1,0]+=d
                table[1,x+1,z+1,1]+=e
                table[2,x+1,y+1,0]+=d
                table[2,x+1,y+1,1]+=e
    # Allow for roundoff in prefix subtraction at the two inclusive endpoints.
    lo=(.01-1.e-14)*total
    hi=(.30+1.e-14)*total
    num,den=c,u
    best=(-1,0,0,0,0)
    for axis in range(3):
        a=table[axis]
        for i in range(1,n+1):
            d=e=0.
            for j in range(1,n+1):
                d+=a[i,j,0]
                e+=a[i,j,1]
                a[i,j,0]=a[i-1,j,0]+d
                a[i,j,1]=a[i-1,j,1]+e
        for top in range(n-1):
            for bottom in range(top+2,min(n+1,top+n)):
                for left in range(n-1):
                    d0=a[bottom,left,0]-a[top,left,0]
                    e0=a[bottom,left,1]-a[top,left,1]
                    for right in range(left+2,min(n+1,left+n)):
                        d=a[bottom,right,0]-a[top,right,0]-d0
                        if d>hi:break  # Further right can only remove more.
                        if d<lo:continue
                        e=a[bottom,right,1]-a[top,right,1]-e0
                        if (c-e)*den>num*(u-d+e):
                            num,den=c-e,u-d+e
                            best=(axis,top,left,bottom,right)
    return best


def optimum(occ,hint):
    """Return (box or None, original IoU, best IoU), with exclusive upper bounds."""
    a,b=np.asarray(occ,dtype=np.float64),np.asarray(hint,dtype=np.float64)
    n=len(a)
    if a.shape!=(n,n,n) or b.shape!=a.shape:raise ValueError('Expected equal cubic grids')
    common=np.minimum(a,b)
    c=float(common.sum())
    if c==0:return None,0.,0.
    u=float(np.maximum(a,b).sum())
    before=c/u
    if n<3 or before==1.:return None,before,before
    axis,t,l,bottom,r=_search(a,common,float(a.sum()),c,u)
    if axis<0:return None,before,before
    start,end=[t,l],[bottom,r]
    start.insert(axis,0)
    end.insert(axis,n)
    # Recompute only the winner directly to reject floating-point ties.
    cut=a.copy()
    cut[tuple(slice(i,j) for i,j in zip(start,end))]=0
    after=float(np.minimum(cut,b).sum()/np.maximum(cut,b).sum())
    if after<=before:return None,before,before
    return tuple(start+end),before,after

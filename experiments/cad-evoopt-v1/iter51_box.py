"""Search one local additive or subtractive cuboid in an occupancy grid."""
import numpy as np
from numba import njit


def edit(a,box,add):
    b=a.copy()
    if box is not None:
        x,y,z,X,Y,Z=box
        b[x:X,y:Y,z:Z]=1 if add else 0
    return b


@njit(inline='always')
def _sum(p,x,y,z,X,Y,Z,k):
    return ((p[X,Y,Z,k]-p[x,Y,Z,k])-(p[X,y,Z,k]-p[x,y,Z,k])
            -(p[X,Y,z,k]-p[x,Y,z,k])+(p[X,y,z,k]-p[x,y,z,k]))


@njit(nogil=True)
def _search(a,h,add,lo,hi,c,u,mass):
    # Prefix volumes of changed material and changed intersection magnitude.
    m,n,o=a.shape
    p=np.zeros((m+1,n+1,o+1,2))
    for i in range(1,m+1):
        for j in range(1,n+1):
            d=e=0.
            for k in range(1,o+1):
                v,t=a[i-1,j-1,k-1],h[i-1,j-1,k-1]
                d+=1.-v if add else v
                e+=t-min(t,v) if add else min(t,v)
                p[i,j,k,0]=d+p[i-1,j,k,0]+p[i,j-1,k,0]-p[i-1,j-1,k,0]
                p[i,j,k,1]=e+p[i-1,j,k,1]+p[i,j-1,k,1]-p[i-1,j-1,k,1]
    sign=1 if add else -1
    lower,upper=(.01-1.e-13)*mass,(.30+1.e-13)*mass
    best=-1.
    # A 2^3 seed permits refinement even if all coarse boxes are oversized.
    mid=(lo+hi-2)//2
    box=np.concatenate((mid,mid+2))
    for sweep in range(7):
        spans=[]
        for axis in range(3):
            options=[]
            if sweep==0 or axis==(sweep-1)%3:
                stride=3 if sweep==0 else 1
                for first in range(lo[axis],hi[axis]-1,stride):
                    for last in range(first+stride,hi[axis]+stride,stride):
                        end=min(last,hi[axis])
                        if end-first>=2:options.append((first,end))
            else:
                options.append((box[axis],box[axis+3]))
            spans.append(options)
        for x,X in spans[0]:
            for y,Y in spans[1]:
                for z,Z in spans[2]:
                    d=_sum(p,x,y,z,X,Y,Z,0)
                    if d<lower or d>upper:continue
                    e=_sum(p,x,y,z,X,Y,Z,1)
                    score=(c+sign*e)/(u+sign*(d-e))
                    if score>best+1.e-14:
                        best=score
                        box[0],box[1],box[2]=x,y,z
                        box[3],box[4],box[5]=X,Y,Z
    return box,best


def optimize(a,h,add):
    """Return (exclusive-end box or None, original soft IoU, achieved soft IoU)."""
    a,h=np.asarray(a,dtype=np.float64),np.asarray(h,dtype=np.float64)
    if a.ndim!=3 or a.shape!=h.shape:raise ValueError('Expected equal 3D grids')
    mass=float(a.sum())
    c,u=float(np.minimum(a,h).sum()),float(np.maximum(a,h).sum())
    before=c/u if u else 0.
    keep=(None,before,before)
    if mass==0 or before==1.:return keep
    axes=[np.flatnonzero(a.any(axis=pair)) for pair in ((1,2),(0,2),(0,1))]
    lo=np.array([v[0] for v in axes])
    hi=np.array([v[-1]+1 for v in axes])
    if np.any(hi-lo<2):return keep
    raw,score=_search(a,h,bool(add),lo,hi,c,u,mass)
    if score<=before+1.e-14:return keep
    box=tuple(map(int,raw))
    b=edit(a,box,add)
    after=float(np.minimum(b,h).sum()/np.maximum(b,h).sum())
    if after<=before:return keep
    return box,before,after

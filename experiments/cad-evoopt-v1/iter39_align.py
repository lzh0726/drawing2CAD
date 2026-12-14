"""Soft occupancy IoU after translation and isotropic inertia scaling, without rotation."""
import numpy as np

N=32
EDGE=np.arange(N+1,dtype=np.float64)


def _moments(grid):
    mass=grid.sum(axis=(-3,-2,-1))
    # Marginal masses are sufficient for the centroid and covariance trace.
    marg=np.stack([grid.sum(axis=dims) for dims in ((-2,-1),(-3,-1),(-3,-2))],axis=-2)
    marg/=np.where(mass>0,mass,1.)[...,None,None]
    x=EDGE[:-1]+.5
    center=(marg*x).sum(-1)
    trace=(marg*(x-center[...,None])**2).sum((-2,-1))
    # Uniform density inside each cell adds variance 1/12 along each axis.
    return mass,center,np.sqrt(2*(trace+3/12))


def _overlap(dst,src,scale):
    # Full length of overlap of a mapped source cell with a unit query cell.
    edges=dst[...,None]+(EDGE-src[...,None])*scale[...,None]
    hi=np.minimum(EDGE[1:,None],edges[...,None,1:])
    lo=np.maximum(EDGE[:-1,None],edges[...,None,:-1])
    return np.maximum(hi-lo,0.)


def aligned(query,peers):
    """Return (B,3) scores for a (B,32,32,32) query and three peers per item, all 0..255."""
    q=np.asarray(query,dtype=np.float64)
    p=np.asarray(peers,dtype=np.float64)
    assert q.shape==(len(q),N,N,N) and p.shape==(len(q),3,N,N,N)
    mq,cq,sq=_moments(q)
    mp,cp,sp=_moments(p)
    ratio=sq[:,None]/sp
    x,y,z=(_overlap(cq[:,None,k],cp[...,k],ratio) for k in range(3))
    # Contract X, Y and Z in turn, retaining rows contiguous in Z.
    shape=p.shape
    t=(x@p.reshape(*shape[:2],N,N*N)).reshape(shape)
    t=y[:,:,None]@t
    t=(t.reshape(*shape[:2],N*N,N)@z.swapaxes(-2,-1)).reshape(shape)
    shared=np.minimum(q[:,None],t).sum(axis=(-3,-2,-1))
    # A mapped peer may extend past the grid. Its full transformed mass counts.
    union=mq[:,None]+mp*ratio**3-shared
    return np.divide(shared,union,out=np.zeros_like(shared),where=union>0)

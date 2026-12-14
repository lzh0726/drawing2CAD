"""Compare two candidates only where their own registered solids differ."""
import numpy as np
from iter27_planes import SCREEN

PAIRS=((0,1),(0,2),(1,2))
MODES=('real','shifted','uniform')


def _camera():
    # Adjoint of iter32_lift.grid_sample, including its zero padding.
    xyz=np.indices((32,)*3).reshape(3,-1).T
    uv=np.einsum('vi,aki->vak',xyz-15.5,SCREEN)*np.sqrt(2.)+15.5
    lo=np.floor(uv).astype(int)
    corners=lo[:,:,None,:]+np.array([[0,0],[1,0],[0,1],[1,1]])
    weight=(1-np.abs(uv[:,:,None,:]-corners)).prod(-1)
    weight[((corners<0)|(corners>=32)).any(-1)]=0.
    x,y=corners.clip(0,31).transpose(3,0,1,2)
    idx=np.arange(8)[None,:,None]*1024+32*y+x
    shift=np.ravel_multi_index(((xyz+8)%32).T,(32,)*3)
    return idx,weight,shift


PIXELS,WEIGHTS,SHIFT=_camera()


def _project(ids,mass):
    w=WEIGHTS[ids]*mass[:,None,None]
    return np.bincount(PIXELS[ids].ravel(),weights=w.ravel(),minlength=8192).reshape(8,1024)


UNIFORM=_project(np.arange(32**3),np.full(32**3,1./32**3))


def features(images,peers):
    """Ordered [Q,A,B,C] images and [A,B,C] grids. Positive favors i over j."""
    images,peers=np.asarray(images),np.asarray(peers)
    n=len(images)
    assert images.shape==(n,4,3,8192) and peers.shape==(n,3,32,32,32)
    assert images.dtype==peers.dtype==np.uint8
    out=np.zeros((3,n,3,3,4),np.float64)
    for b in range(n):
        view=images[b].reshape(4,3,8,1024).astype(float)/255.
        err=np.abs(view[1:]-view[0])
        grid=peers[b].reshape(3,-1).astype(np.int16)
        for k,(i,j) in enumerate(PAIRS):
            diff=np.abs(grid[i]-grid[j])
            ids=np.flatnonzero(diff)
            if not len(ids):continue
            mass=diff[ids]/diff.sum()
            weights=np.stack([_project(ids,mass),_project(SHIFT[ids],mass),UNIFORM])
            def pool(x):return np.einsum('mvp,cvp->mcv',weights,x)
            a,c=pool(err[i]),pool(err[j])
            gap=c-a
            visible=pool(np.abs(view[i+1]-view[j+1])).sum(-1)
            # Absolute advantage, relative to visible differences, vote, worst-two advantage.
            out[:,b,k,:,0]=gap.mean(-1)
            out[:,b,k,:,1]=gap.sum(-1)/np.maximum(visible,8./255.)
            out[:,b,k,:,2]=(np.sign(gap)*(np.abs(gap)>1./255.)).mean(-1)
            out[:,b,k,:,3]=(np.sort(c)[...,-2:]-np.sort(a)[...,-2:]).mean(-1)
    assert np.isfinite(out).all()
    return out.reshape(3,n,3,12)


def check():
    # A single voxel must hit its own sub-pixel center in each ordered view.
    point=np.array([18,13,20])
    idx=np.ravel_multi_index(point,(32,)*3)
    w=_project(np.array([idx]),np.ones(1))
    uv=SCREEN@((point-15.5)*(np.sqrt(2.)*256/32))/8+15.5
    y,x=np.indices((32,32))
    np.testing.assert_allclose(w.sum(1),1.,atol=1.e-12)
    np.testing.assert_allclose(w@np.stack([x.ravel(),y.ravel()],axis=1),uv,atol=1.e-12)
    images=np.zeros((1,4,3,8192),np.uint8)
    peers=np.zeros((1,3,32,32,32),np.uint8)
    images[0,2,0,w.ravel()>0]=255
    assert not features(images,peers).any()
    peers[0,1].flat[idx]=255
    f=features(images,peers)
    assert abs(f[0,0,0,0]-1)<1.e-12 and (f[1:,0,0,0]<.5).all()
    assert f[0,0,0,:4].min()>.99 and not f[0,0,0,4:].any()
    moved=features(images,np.roll(peers,8,axis=(2,3,4)))
    np.testing.assert_array_equal(moved[0],f[1])
    np.testing.assert_array_equal(moved[2],f[2])
    images[0,2,0]=np.roll(images[0,2,0],1024)
    assert features(images,peers)[0,0,0,0]<.5
    rng=np.random.default_rng(42)
    x=rng.integers(256,size=(2,4,3,8192),dtype=np.uint8)
    g=rng.integers(256,size=(2,3,32,32,32),dtype=np.uint8)
    f=features(x,g)
    assert f.shape==(3,2,3,12) and f.dtype==np.float64
    for order in ((1,0,2),(2,1,0),(1,2,0)):
        h=features(x[:,[0,*[k+1 for k in order]]],g[:,order])
        for k,(i,j) in enumerate(PAIRS):
            a,b=order[i],order[j]
            m=PAIRS.index(tuple(sorted((a,b))))
            np.testing.assert_array_equal(h[:,:,k],f[:,:,m]*(1 if a<b else -1))

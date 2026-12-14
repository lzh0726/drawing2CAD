"""Estimate three shape stretches from the changes in multi-view silhouette widths."""
from pathlib import Path
import cv2
import numpy as np
from iter32_grid import SCREEN,bounds,STEP,TRI,fraction

ANGLES=np.arange(12)*np.pi/12
UV=np.stack((np.cos(ANGLES),np.sin(ANGLES)),axis=-1)
RAYS=UV@SCREEN
FIT=slice(1,7)
CHECK=[0,7]
cv2.setNumThreads(1)


def widths(row,masks):
    v=[]
    for j,name in enumerate(row['images']):
        path=Path(name).resolve()
        assert path.is_relative_to(Path('/data/lzh')) and 'holdout' not in path.parts
        a=cv2.imread(str(path),cv2.IMREAD_COLOR)
        mask=cv2.inRange(a,(0,0,0),(232,232,232))
        assert mask.shape==(256,256) and np.array_equal(
            cv2.resize(mask,(32,32),interpolation=cv2.INTER_AREA).ravel(),masks.reshape(8,-1)[j])
        edges=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        hull=cv2.convexHull(np.concatenate(edges)).reshape(-1,2)
        v.append(np.ptp(hull@UV.T,axis=0))
    return np.stack(v)


def original(blob,mask):
    tri=np.frombuffer(blob,dtype=TRI,offset=84)['points'].astype(float)
    p=tri-(tri.max((0,1))+tri.min((0,1)))*.5
    corners=np.einsum('vi,aki->avk',p.reshape(-1,3),SCREEN,optimize=False)
    ext=np.stack((corners.min(1),corners.max(1)),1)
    return p*((bounds(mask)*ext).sum()/np.square(ext).sum())


def spans(p):
    # Jacobian of the support width at the current two extremal points.
    x=p.reshape(-1,3)
    jac=[]
    for r in RAYS:
        z=x@r.T
        jac.append((x[z.argmax(0)]-x[z.argmin(0)])*r)
    return np.stack(jac)


def fit(jac,target,peer):
    change=target-peer
    a=jac[FIT].reshape(-1,3)
    y=change[FIT].ravel()
    if np.mean(y*y)<1:return None
    # Penalize a 10% differential stretch as 0.3 px RMS. Ignore global zoom.
    w=np.ones(len(y))
    for _ in range(3):
        b=a.T*w
        dx=np.linalg.solve(b@a+(np.eye(3)-1/3)*9*len(y),b@y)
        w=1/np.maximum(1,np.abs(y-a@dx)/3)
    scale=1+dx
    if scale.min()<.70 or scale.max()>1.30 or scale.max()/scale.min()<1.015:return None
    return scale


def accept(before,new,target,peer):
    # Evaluate the new extremal points, not the training linearization.
    delta=new.sum(-1)-before.sum(-1)
    residual=target-peer
    loss=lambda a:float(np.mean(np.abs(a)))
    return all(loss((residual-delta)[i])<.9*loss(residual[i]) for i in (FIT,CHECK))


def measure(p):
    a,b,c=p.transpose(1,0,2)
    volume=abs(np.sum(np.cross(a,b)*c))/(6*STEP**3)
    if abs(p).max()>STEP*16 or volume<=0:return
    g,odd=fraction(p)
    if odd>80 or abs(g.sum()/volume-1)>.12 or g.max()<=0:return
    return np.rint(255*np.clip(g,0,1)).astype('uint8')


def check():
    from test_iter32_grid import block
    p=block([-6,-3,-1.5],[6,3,1.5])
    j=spans(p)
    v=j.sum(-1)
    assert np.allclose(v,abs(RAYS)@np.ptp(p.reshape(-1,3),axis=0))
    assert fit(j,v,v) is None
    for k in range(3):
        r=np.roll([1.18,.94,.89],k)
        t=spans(p*r).sum(-1)
        s=fit(j,t,v)
        assert s is not None and np.max(abs(s-r))<.015
        assert accept(j,spans(p*s),t,v)
        assert not accept(j,spans(p*s),v,t)
        assert not accept(j,spans(p*s),np.vstack([v[:1],t[1:7],v[7:]]),v)
        g=measure(p*s)
        assert abs(g.sum()/255/(12*6*3*s.prod())-1)<.06
    assert fit(j,2*v,v) is None and fit(j,1.10*v,v) is None

"""Validate depth sign against actual visible image gradients, using training rows only."""
import os,time
from pathlib import Path
import cv2
import numpy as np
from bench_manifest import RUN,digest,read,publish
from iter2_joint import pin
from no_retrieval_depth_data import D,SCREEN,DEPTH,OUT as DATA,CACHE,ROOT

OUT=RUN/'no_retrieval/depth_sign_v1'
OPP=np.array([np.flatnonzero((D==-u).all(1))[0] for u in D])
cv2.setNumThreads(1)


def check(x,z):
    # Opposite sign selects the back surface. Reverse u to restore screen coordinates.
    zp=z[OPP,:,::-1].astype(np.int16)
    z=z.astype(np.int16)
    # Require neighboring pixel centers fully in foreground under both signs.
    mask=((x[0]>244)&(z>0)&(zp>0)).astype(np.uint8)
    m=np.stack([cv2.erode(a,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0) for a in mask])>0
    visible=(x[2]>=32)&m
    def edges(v):
        a=np.zeros_like(v)
        for axis in (1,2):
            d=np.abs(v-np.roll(v,1,axis))
            a=np.maximum(a,np.maximum(d,np.roll(d,-1,axis)))
        return (a>=2)&m
    front,back=edges(z),edges(zp)
    # Shared edges carry no information about sign.
    a=front&~back
    b=back&~front
    count=lambda u:u.sum((1,2))
    return np.stack([count(a),count(b),count(a&visible),count(b&visible)],1)


def main():
    assert np.array_equal(SCREEN[OPP],SCREEN*np.array([[-1.],[1.]]))
    data=read(DATA/'summary.json')
    assert data['passed'] and data['depth']==digest(DEPTH)
    paths=read(ROOT/'dataset.json')
    assert digest(ROOT/'indices.json')==paths['indices'] and paths['hashes']['images']==digest(CACHE/'images.npy')
    idx=read(ROOT/'indices.json')['train']
    assert len(idx)==9223 and max(idx)<9256
    pin(OUT/'protocol.json',dict(n=len(idx),labels=digest(DATA/'summary.json'),images=paths['hashes']['images'],
        script=digest(Path(__file__)),orientation=OPP.tolist(),purpose='Direction of first-hit depth. Training data only.',
        rule='Depth jumps >=2 bins, erode shared foreground by 1. Prediction support = input Canny channel >=32/255 on sign-specific edges. At least 20 distinct pixels for each sign per design. Paired mean lower 95% >0; all 8 aggregate directions positive.'))
    imgs=np.load(CACHE/'images.npy',mmap_mode='r',allow_pickle=False)
    depth=np.load(DEPTH,mmap_mode='r',allow_pickle=False)
    rows=[]
    for j in idx:
        rows.append(check(imgs[j],depth[j]))
        if len(rows)%1000==0:publish(OUT/'progress.json',dict(n=len(rows),pid=os.getpid()))
    a=np.stack(rows)
    def rates(q):return q[...,2:]/np.maximum(q[...,:2],1)
    counts=a.sum(1)
    ok=(counts[:,:2]>=20).all(1)
    s=rates(counts[ok])
    delta=s[:,0]-s[:,1]
    r=np.random.default_rng(42)
    ci=np.quantile(np.concatenate([delta[r.integers(len(s),size=(100,len(s)))].mean(1) for _ in range(100)]),[.025,.975])
    per=rates(a.sum(0))
    pin(OUT/'summary.json',dict(n=len(a),informative=int(ok.sum()),rates=s.mean(0).tolist(),mean=float(delta.mean()),
        ci=ci.tolist(),higher=int((delta>0).sum()),lower=int((delta<0).sum()),by_view=per.tolist(),
        passed=bool(ci[0]>0 and (per[:,0]>per[:,1]).all()),protocol=digest(OUT/'protocol.json')))


if __name__=='__main__':
    assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
    os.umask(0o077)
    main()

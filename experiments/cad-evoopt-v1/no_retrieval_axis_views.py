"""Rotate the world behind eight input images by changing camera order and screen bases."""
from pathlib import Path
import os
import fcntl
import hashlib
import subprocess
import sys
import cv2
import numpy as np
import torch
from bench_manifest import RUN,MAN,lines,read,digest,publish
from iter2_joint import pin
from iter27_planes import SCREEN,D
from no_retrieval_fit64 import field,load,W
from no_retrieval_data64 import image
from no_retrieval_cavity_controls import OUT as CONTROL,CACHE as SYNTH

OUT=RUN/'no_retrieval/dev_axis64_v1'
CACHE=Path('/data/lzh/cache/cad_evoopt_v1/no_retrieval/dev_axis64_v1')
# Input x or y becomes the new z direction. No reordering of labels.
RX=np.array([[0,0,-1],[0,1,0],[1,0,0]])
RY=np.array([[1,0,0],[0,0,-1],[0,1,0]])
ROT=(np.eye(3,dtype=int),RX,RY)
cv2.setNumThreads(1)


def mapping(R):
    assert np.array_equal(R.T@R,np.eye(3)) and np.linalg.det(R)==1
    for j,d in enumerate(D):
        src,=np.flatnonzero((D==d@R).all(1))
        M=SCREEN[j]@R@SCREEN[src].T
        assert np.allclose(M@M.T,np.eye(2)) and np.allclose(M@SCREEN[src],SCREEN[j]@R)
        yield src,M


def views(raw,R):
    # Canonical common scale is obtained from the foreground of the inputs only.
    mats=list(mapping(R))
    def span(item):
        j,M=item
        xy=cv2.findNonZero(cv2.inRange(raw[j],(0,0,0),(232,232,232)))
        hull=cv2.convexHull(xy)[:,0,:]
        return float(np.ptp(hull@M.T,axis=0).max()+1.)
    factor=255./max(map(span,mats))
    imgs=[]
    for src,m in mats:
        a=factor*m
        mat=np.column_stack([a,127.5-a@np.full(2,127.5)])
        u=cv2.warpAffine(raw[src],mat,(256,256),flags=cv2.INTER_LINEAR,borderValue=(255,255,255))
        imgs.append(u)
    return imgs,factor


def encode(raw):
    features=[]
    for im in raw:
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        mask=cv2.inRange(im,(0,0,0),(232,232,232))
        features.append(np.stack([cv2.resize(x,(64,64),interpolation=cv2.INTER_AREA) for x in (mask,255-gray,cv2.Canny(gray,40,100))]))
    return np.stack(features,axis=1)


def undo(x,R,k):
    # Query transformed field at locations corresponding to the original voxel centers.
    order=np.argmax(abs(R),axis=1)
    for j in np.flatnonzero(R.sum(1)<0):x=np.flip(x,j)
    x=x.transpose(np.argsort(order))
    if abs(k-1)<1e-10:return np.ascontiguousarray(x)
    at=(np.arange(64)-31.5)*k+31.5
    lo=np.floor(at).astype(int)
    frac=(at-lo).astype(np.float32)[:,None,None]
    for axis in range(3):
        q=np.moveaxis(x,axis,0)
        p=np.pad(q,((1,1),(0,0),(0,0)))
        v=p[np.clip(lo+1,0,65)]*(1-frac)+p[np.clip(lo+2,0,65)]*frac
        x=np.moveaxis(v,0,axis)
    return np.ascontiguousarray(x)


def policy(pred):
    old,x,y=pred
    both=.5*(x+y)
    return dict(original=old,x_up=x,y_up=y,mean=(old+x+y)/3,
                conservative=.50*old+.50*both,median=np.median(pred,axis=0))


def test():
    rng=np.random.default_rng(42)
    a=rng.uniform(-80,80,(32,3))
    x=np.zeros((64,)*3,dtype=np.float32)
    x[20,29,40]=1
    for R in ROT:
        for j,(s,M) in enumerate(mapping(R)):
            assert np.allclose(a@SCREEN[s].T@M.T,a@R.T@SCREEN[j].T)
        v=R@(np.array([20,29,40])-31.5)+31.5
        w=np.zeros_like(x)
        w[tuple(v.astype(int))]=1
        assert np.array_equal(undo(w,R,1),x)
        assert np.allclose(undo(w,R,1.0000001),x,atol=1e-5)
    print('camera and inverse-grid tests passed')


def synthetic():
    design=read(CONTROL/'design.json')
    assert digest(CONTROL/'design.json')==read(CONTROL/'predicted.json')['design']
    # Distinct solids may have identical pixels, so keep every anonymous input.
    assets={}
    for k in sorted(p for p in SYNTH.iterdir() if p.is_dir()):
        assets.setdefault(tuple(digest(f) for f in sorted(k.glob('*.png'))),[]).append(k)
    rows=[]
    for case in design['cases']:
        p=assets[tuple(case['inputs'])].pop()
        rows.append(dict(id=p.name,images=[str(f) for f in sorted(p.glob('*.png'))]))
    assert len({r['id'] for r in rows})==36
    return rows


def state(phase,**kw):
    publish(OUT/'progress.json',dict(phase=phase,pid=os.getpid(),**kw))


def predict():
    torch.set_num_threads(5)
    test()
    model=load('cpu')
    rows=lines(MAN/'image_dev.jsonl')
    assert len(rows)==60 and len({r['id'] for r in rows})==60
    assert all(len(r['images'])==8 and set(r)=={'id','images'} for r in rows)
    rows+=synthetic()
    pin(OUT/'protocol.json',dict(n=60,synthetic=36,retrieval=False,manifest=digest(MAN/'image_dev.jsonl'),
        data=digest(CONTROL/'design.json'),model=digest(W),
        scripts={k:digest(Path(k)) for k in ('no_retrieval_axis_views.py','no_retrieval_axis_audit.py','no_retrieval_fit64.py','no_retrieval_field_margin.py')},
        rule='Original plus two proper rotations to exchange horizontal axes and z. One scale per stack, no reference frames.',
        primary='conservative mix .5 original and .25 for each new view set. Soft volume gain >=.005, lower CI>0 and fewer overfilled cases vs original on Dev. Diagnostic only.'))
    cache={}
    for j in range(0,len(rows),6):
        part=rows[j:j+6]
        obs=[]
        scales=[]
        for row in part:
            p=[Path(f).resolve() for f in row['images']]
            assert all(q.is_relative_to('/data/lzh') and 'holdout' not in q.parts for q in p)
            raw=[cv2.imread(str(f)) for f in p]
            enc=encode(raw)
            assert np.array_equal(enc,image(row)[0])
            obs.append(enc)
            scales.append(1.)
            for R in ROT[1:]:
                r,k=views(raw,R)
                obs.append(encode(r))
                scales.append(k)
        values=field(model,torch.from_numpy(np.stack(obs)),'cpu').numpy()
        for i,row in enumerate(part):
            idx=3*i
            record=np.stack([undo(values[idx+t],R,scales[idx+t]) for t,R in enumerate(ROT)])
            assert np.isfinite(record).all() and record.shape==(3,64,64,64)
            f=CACHE/(row['id']+'.npy')
            if not f.exists():
                with f.with_suffix('.pending').open('wb') as stream:np.save(stream,record)
                f.with_suffix('.pending').replace(f)
            else:assert np.array_equal(record,np.load(f,allow_pickle=False))
            cache[row['id']]=dict(sha=digest(f),scales=scales[idx:idx+3])
        state('prediction',n=len(cache))
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),rows=cache))


if __name__=='__main__':
    os.umask(0o077)
    assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True,parents=True)
    CACHE.mkdir(exist_ok=True,parents=True)
    with (OUT/'driver.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'sealed.json').exists():predict()
        subprocess.run([sys.executable,'-B','no_retrieval_axis_audit.py'],check=True)

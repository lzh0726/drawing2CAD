"""Visible scanline spans on the fixed train-only images. No CAD geometry here."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os,time,fcntl
import cv2
import numpy as np
from numba import njit
from bench_manifest import RUN,SIM,read,lines,digest,publish
from iter2_joint import pin
from iter2_retrieval import POOL,CACHE
from iter2_index import PARENT

OUT=RUN/'iteration2/face_widths'
FEATURES=CACHE.parent/'face_widths_v1.npy'
CUTS=np.array([1,2,3,4,5,6,8,10,13,16,20,25,32,40,50,64,80,100,128,160,200,256])
PERM=np.random.default_rng(42).permutation(64)
cv2.setNumThreads(1)


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


@njit(nogil=True)
def scan(x):
    # Consecutive foreground, non-ink face, and face of consistent shading.
    hist=np.zeros((3,257),np.int64)
    for i in range(x.shape[0]):
        a=b=c=0
        last=256
        for j in range(x.shape[1]):
            g=int(x[i,j])
            if g==256:
                if a:hist[0,a]+=1
                a=0
            else:a+=1
            if g>40 and g!=256:
                b+=1
                if c and abs(last-g)>10:
                    hist[2,c]+=1
                    c=0
                c+=1
            else:
                if b:hist[1,b]+=1
                if c:hist[2,c]+=1
                b=c=0
            last=g
        if a:hist[0,a]+=1
        if b:hist[1,b]+=1
        if c:hist[2,c]+=1
    return hist


def disrupt(a):
    return a.reshape(8,32,8,32,8).transpose(0,1,3,2,4).reshape(-1,64)[:,PERM].reshape(
        8,32,32,8,8).transpose(0,1,3,2,4).reshape(8,256,256)


def features(a):
    h=np.stack([scan(v)+scan(v.T) for v in a])
    size=h*np.arange(257)
    count=h.sum(2,keepdims=True).clip(min=1)
    area=size.sum(2,keepdims=True).clip(min=1)
    vals=np.concatenate([h.cumsum(2)[:,:,CUTS[:-1]]/count,size.cumsum(2)[:,:,CUTS[:-1]]/area,
                         np.log(area/count),area/(256*512)],axis=2).reshape(8,-1)
    return np.concatenate([vals.mean(0),vals.std(0),vals.min(0),vals.max(0)]).astype('f')


def encode(row,original):
    a=np.empty((8,256,256),np.int16)
    assert len(row['images'])==8
    for j,p in enumerate(row['images']):
        path=Path(p).resolve()
        assert path.is_relative_to(Path('/data/lzh')) and 'holdout' not in path.parts
        b=cv2.imread(str(path),cv2.IMREAD_COLOR)
        gray=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)
        mask=cv2.inRange(b,(0,0,0),(232,232,232))
        assert b.shape==(256,256,3)
        for t,img in enumerate((mask,255-gray)):
            assert np.array_equal(cv2.resize(img,(32,32),interpolation=cv2.INTER_AREA).ravel(),original[t,j])
        a[j]=gray
        a[j][mask==0]=256
    return np.stack([features(a),features(disrupt(a))])


def check():
    for r in [[256,82,82,0,123,123,123,256],[256,82,82,123,123,123,256,256]]:
        t=scan(np.asarray([r],dtype=np.int16))
        assert t[0,6 if r[3]==0 else 5]==1 and t[0].sum()==1
        assert t[1].sum()==(2 if r[3]==0 else 1)
        assert t[2,2]==t[2,3]==1 and t[2].sum()==2
    a=np.full((8,256,256),256,dtype=np.int16)
    a[:,12:243,27:229]=93
    a[:,:,31]=256
    a[:,84:171,76:145]=0
    b=disrupt(a)
    def cells(t):return np.sort(t.reshape(8,32,8,32,8).transpose(0,1,3,2,4).reshape(-1,64),axis=1)
    assert np.array_equal(cells(a),cells(b))
    assert not np.allclose(features(a),features(b))
    assert np.allclose(features(a),features(a[::-1].transpose(0,2,1)))
    assert np.isfinite(features(np.full_like(a,256))).all()


def run():
    check()
    audit=read(SIM/'split_audit.json')
    assert audit['status']=='passed' and not any(audit['intersections'].values())
    assert digest(PARENT)==audit['pool_candidates_sha256']
    assert digest(POOL)==read(SIM/'retrieval/reference_pool_audit.json')['pool20k_sha256']
    items=lines(POOL)
    ids={r['id'] for r in lines(PARENT)}
    assert len(items)==len({r['id'] for r in items})==20000
    assert all(r['id'] in ids and r['reference_status']=='valid' for r in items)
    pin(OUT/'protocol.json',dict(script=digest(Path('iter34_chords.py')),source=digest(POOL),
        signal='Original eight images vs same fixed seed-42 permutation within 8x8 cells. Same foreground and grayscale means.',
        target='Compare inertia-normalized log-volume estimates and same-triple CAD ranking. Train pool only.',
        checks='Width, ink and shade discontinuity; within-block histogram; transpose; view permutation; empty image.'))
    assert not FEATURES.exists()
    blocks=[]
    with ThreadPoolExecutor(6) as ex:
        for start in range(0,len(items),400):
            x=np.load(CACHE/(str(start)+'.npy'),allow_pickle=False).reshape(400,3,8,1024)
            blocks.append(np.stack(list(ex.map(encode,items[start:start+400],x))))
            state('measure',start+400)
    f=np.concatenate(blocks)
    assert f.shape==(20000,2,528) and np.isfinite(f).all()
    tmp=FEATURES.with_suffix('.pending')
    with tmp.open('xb') as file:np.save(file,f,allow_pickle=False)
    tmp.replace(FEATURES)
    pin(OUT/'report.json',dict(status='completed',n=len(f),matched_views=8*len(f),features=digest(FEATURES),
        protocol=digest(OUT/'protocol.json'),different=int(np.any(f[:,0]!=f[:,1],axis=1).sum())))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as file:
        fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('check')
                run()
                state('completed',20000)
            except Exception:
                state('attention_required')
                raise

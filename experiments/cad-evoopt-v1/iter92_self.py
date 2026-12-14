"""Training-only potential of adjusting material thickness one axis at a time."""
from pathlib import Path
import os,fcntl
import numpy as np
from bench_manifest import digest,read
from iter58_bound import registered,NEW,SOURCE,agreement,bound,aligned,connected,pin,prev
from iter60_trial import state
import iter60_trial as job

OUT=prev.OUT.parent/'axis_thickness'
NAMES=['original','x_plus','x_minus','y_plus','y_minus','z_plus','z_minus']


def limits(a):
    lo,hi=[],[]
    for k in range(3):
        ix=np.flatnonzero(a.any(tuple(j for j in range(3) if j!=k)))
        if not len(ix):return None
        lo.append(ix[0])
        hi.append(ix[-1]+1)
    return tuple(zip(lo,hi))


def options(a):
    assert a.shape==(32,32,32) and np.isfinite(a).all() and 0<=a.min()<=a.max()<=1 and a.max()>0
    stack=np.repeat(a[None],7,axis=0)
    if not connected(a>0):return stack
    box=limits(a)
    window=tuple(slice(*p) for p in box)
    crop=a[window]
    mass=crop.sum()
    for k in range(3):
        base=np.moveaxis(crop,k,0)
        for n,func in enumerate((np.maximum,np.minimum)):
            # Outside the tight box the added object is empty and the eroding complement is empty.
            b=base.copy()
            func(b[:-1],base[1:],out=b[:-1])
            func(b[1:],base[:-1],out=b[1:])
            if not .01-1.e-8<=abs(b.sum()/mass-1.)<=.30+1.e-8:continue
            dst=stack[1+2*k+n]
            dst[window]=np.moveaxis(b,0,k)
            if limits(dst)!=box or not connected(dst>0):dst[:]=a
    return stack


def check():
    a=np.zeros((32,)*3)
    a[:16,5:17,8:16]=1.
    assert np.all(options(a)==a)
    a[5:11,9:13,8:16]=0.
    c=options(a)
    assert c.sum((1,2,3)).tolist()==[1344,1408,1280,1440,1248,1344,1344]
    assert all(limits(t)==limits(a) for t in c)
    assert np.all(c[1::2]>=a) and np.all(c[2::2]<=a)
    assert np.array_equal(options(a.transpose(2,1,0))[5],c[1].transpose(2,1,0))
    a[:]=0
    a[2:4,2:6,2:8]=1
    a[18:20,2:6,2:8]=1
    assert np.all(options(a)==a)


def run():
    check()
    pairs,_=registered()
    pin(OUT/'protocol.json',dict(parent=SOURCE,grid=digest(NEW),scripts={k:digest(Path(k+'.py')) for k in
        ('iter92_self','iter58_bound','iter39_align','iter53_cut','iter45_screen')},
        scope='7714 training pairs only. Proxy opportunity, no policy choices from truth.',
        arms=NAMES,definition='Axis one-cell min/max within existing bounding box, unchanged bounds and 6-connectivity, 1-30% mass change.',
        gate='Upper bound of shared fixed/aligned gain at least .010. A pass permits only a blind train screen.'))
    grid=np.load(NEW,mmap_mode='r',allow_pickle=False)
    fixed,scaled=[],[]
    edits=np.zeros(6,int)
    for i in range(0,len(pairs),16):
        b=pairs[i:i+16]
        a=grid[b[:,1]].astype(float)/255
        candidates=np.stack([options(z) for z in a])
        edits+=(candidates[:,1:]!=a[:,None]).any(axis=(2,3,4)).sum(0)
        target=grid[b[:,0]].astype(float)/255
        fixed.extend(agreement(target,candidates))
        aligned_scores=[aligned(target,candidates[:,[0,j,j+1]]) for j in [1,3,5]]
        scaled.extend(np.column_stack([aligned_scores[0],aligned_scores[1][:,1:],aligned_scores[2][:,1:]]))
        if i%160==0:state('screen',i+len(b))
    x,y=map(np.asarray,(fixed,scaled))
    assert x.shape==y.shape==(7714,7)
    baselines=read(prev.OUT/'report.json')['metrics']
    detail={}
    for key,z in (('fixed',x),('aligned',y)):
        assert np.isfinite(z).all() and z.min()>=0 and z.max()<=1.000001
        ref=float(z[:,0].mean())
        assert abs(ref-baselines[key]['over_original']['old'])<1.e-8
        detail[key]=dict(original=ref,best=float(z.max(1).mean()),
            always_delta=dict(zip(NAMES[1:],(z[:,1:]-z[:,0:1]).mean(0).tolist())))
    policy={}
    for key,ix in [('any',list(range(7))),('more',[0,1,3,5]),('less',[0,2,4,6])]:
        policy[key]=bound(x[:,ix]-x[:,0:1],y[:,ix]-y[:,0:1])
    pin(OUT/'report.json',dict(status='completed',n=len(x),protocol=digest(OUT/'protocol.json'),
        limits=policy,changes=dict(zip(NAMES[1:],edits.tolist())),metrics=detail,
        passed=bool(policy['any']['common_upper']>=.010)))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(16)
    job.OUT=OUT
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('verify')
                run()
                state('completed',7714)
            except Exception:
                state('attention_required')
                raise

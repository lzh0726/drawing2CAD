"""Check missing train meshes and retry only unstable rays at two higher sampling rates."""
from collections import Counter
from pathlib import Path
import os,fcntl,time
import numpy as np
from bench_manifest import publish,read,digest
from iter32_screen import GRIDS,OUT as ORIGINAL,pin,meshes
from iter32_grid import SCREEN,STEP,N,TRI,fraction,bounds,measured,agreement
from iter5_pairs import features
from iter17_screen import evidence

OUT=ORIGINAL.parent/'material_retry'
RECOVERED=GRIDS.parent/'material_grid_extra_v1.npz'


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,pid=os.getpid(),at=time.time(),
         start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def sample(vertices,rate,volume):
    g,odd=fraction(vertices,rate)
    return g,odd,abs(float(g.sum()/volume)-1)


def retry(blob,mask):
    if not blob or len(blob)<=84 or len(blob)!=84+50*int.from_bytes(blob[80:84],'little'):return 'format',None
    m=np.frombuffer(blob,dtype=TRI,offset=84)['points'].astype('float64')
    if not np.isfinite(m).all():return 'nonfinite',None
    p=m-(m.max((0,1))+m.min((0,1)))*.5
    corners=np.einsum('vi,aki->avk',p.reshape(-1,3),SCREEN,optimize=False)
    ext=np.stack((corners.min(1),corners.max(1)),1)
    if not ext.any():return 'empty',None
    obs=bounds(mask)
    factor=(obs*ext).sum()/np.square(ext).sum()
    p*=factor
    if np.abs(obs-factor*ext).max()>10:return 'reprojection',None
    if np.abs(p).max()>STEP*N/2:return 'clipping',None
    a,b,c=p.transpose(1,0,2)
    volume=abs(np.sum(np.cross(a,b)*c))/(6*STEP**3)
    if volume<=0:return 'volume',None
    v,odd,e=sample(p,4,volume)
    reason='odd' if odd>80 else 'mass' if e>.12 else 'blank' if v.max()<=0 else 'control'
    # A second, denser independent set of rays, not a relaxation on missing values.
    x,i,u=sample(p,8,volume)
    y,j,w=sample(p,16,volume)
    if max(i,j)>80 or max(u,w)>.05 or np.abs(x-y).sum()/volume>.08:return reason,None
    grid=np.rint(255*np.clip(y,0.,1.)).astype('uint8')
    if not grid.any() or abs(grid.sum()/(255*volume)-1)>.05:return reason,None
    return reason,grid


def check():
    from test_iter32_grid import block
    for dims in ([12,4,.125],[10,10,10]):
        d=np.array(dims,dtype=float)
        t=block(-d/2,d/2)
        for rate in [4,8,16]:
            q,i,e=sample(t,rate,float(d.prod()))
            assert i==0 and e<1.e-5 and q.min()>=0 and q.max()<=1.00001


def run():
    cfg=read(ORIGINAL/'registered.json')
    assert cfg['grid']==digest(GRIDS)
    check()
    items,train,_,pairs,_=evidence()
    data=np.load(GRIDS,mmap_mode='r',allow_pickle=False)
    present=data.reshape(len(data),-1).any(1)
    assert cfg['accepted']==int(present.sum())==17631
    missing=train[~present[train]]
    assert len(missing)==365 and set(np.flatnonzero(present))<=set(train)
    control=np.random.default_rng(42).choice(np.flatnonzero(present),64,replace=False)
    pin(OUT/'protocol.json',dict(screen=digest(ORIGINAL/'protocol.json'),grid=cfg['grid'],seed=42,
        files={f:digest(Path(f)) for f in ['iter32_grid.py','iter32_screen.py','iter36_retry.py','iter17_screen.py','test_iter32_grid.py']},
        scope='All 365 missing train meshes plus 64 seed-42 accepted controls. Same 7985 fitting triples. No held mesh, no scores for retry.',
        accept='Same projection, scale, bounds and 32-cube. New 8x8 and 16x16 rays per cell must both meet <=80 odd, <=5% mass error, <=8% mutual L1/mass; quantized final <=5% mass error.',
        control='At least 48 of 64 pass stricter sampling. Median overlap against old >=.92. No old grid overwritten. Same .95 coverage requirement.'))
    images=features()
    counts,win=Counter(),Counter()
    extra={}
    ctrl=[]
    seen=set()
    for j,blob in meshes(items,np.concatenate((missing,control))):
        assert j not in seen
        seen.add(j)
        kind,g=retry(blob,images[j,0])
        assert (kind=='control')==bool(present[j])
        if present[j]:
            reproduction=measured(blob,images[j,0])
            assert np.array_equal(data[j],reproduction[0])
            if g is not None:ctrl.append(float(agreement(g[None],data[j][None,None])[0,0]))
        else:
            counts[kind]+=1
            if g is not None:
                extra[j]=g
                win[kind]+=1
        if not len(seen)%32:state('retry',len(seen))
    assert len(seen)==429 and len(set(extra).intersection(set(control)))==0
    idx=np.array(sorted(extra),dtype=int)
    saved=np.stack([extra[h] for h in idx]) if extra else np.zeros((0,N,N,N),np.uint8)
    assert not present[idx].any()
    valid=present[pairs]
    before=valid.all(1)
    updated=present.copy()
    updated[idx]=True
    after=updated[pairs].all(1)
    assert len(pairs)==7985 and before.sum()==7575 and (before<=after).all()
    median=float(np.median(ctrl)) if ctrl else 0.
    assert not RECOVERED.exists()
    tmp=RECOVERED.with_suffix('.pending')
    with tmp.open('xb') as f:np.savez(f,idx=idx,grid=saved)
    tmp.replace(RECOVERED)
    pin(OUT/'report.json',dict(status='completed',protocol=digest(OUT/'protocol.json'),cache=digest(RECOVERED),
        rejected=dict(counts),recovered=dict(win),controls=dict(count=len(ctrl),median=median),
        n=len(pairs),old=int(before.sum()),new=int(after.sum()),coverage=float(after.mean()),
        missing_queries=int((~valid[:,0]).sum()),missing_peers=int((~valid[:,1:].all(1)).sum()),
        distinct_missing=len(set(pairs[~valid])),passed=bool(len(ctrl)>=48 and median>=.92 and after.mean()>=.95)))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('inputs')
                run()
                state('completed',429)
            except Exception:
                state('attention_required')
                raise

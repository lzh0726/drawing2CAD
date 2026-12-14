"""Precondition for training. Is registered material overlap informative on fitting triples?"""
import fcntl,os,time
from pathlib import Path
import numpy as np
from bench_manifest import digest,publish,read
from iter2_joint import pin
from iter5_voxel import CACHE,meshes,population
from iter14_rank import I,PAIRS,NFIT,inputs,rank,summary
from iter32_grid import N,measured,agreement

OUT=I/'material_grid'
GRIDS=CACHE.parent/'material_grid_v1.npy'


def state(phase,n=0):
    publish(OUT/'state.json',dict(pid=os.getpid(),phase=phase,n=n,at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def grid(items,images,train):
    if GRIDS.exists():
        assert digest(GRIDS)==read(OUT/'registered.json')['grid']
        return np.load(GRIDS,mmap_mode='r',allow_pickle=False)
    data=np.zeros((len(items),N,N,N),np.uint8)
    valid=[]
    counts=set()
    from test_iter32_grid import check
    check()
    for n,(i,raw) in enumerate(meshes(items,train),1):
        assert i not in counts
        counts.add(i)
        m=measured(raw,images[i,0])
        if m:
            data[i],e,v=m
            valid.append((e,v))
        if not n%400:state('register',n)
    assert counts==set(train)
    tmp=GRIDS.with_suffix('.pending')
    with tmp.open('wb') as f:np.save(f,data)
    pin(OUT/'registered.json',dict(grid=digest(tmp),mesh_count=n,accepted=len(valid),
        pixel_and_mass_error_quantiles=np.quantile(valid,[.5,.9,.99,1],axis=0).tolist()))
    tmp.replace(GRIDS)
    return data


def run():
    files=['iter32_grid.py','iter32_screen.py','test_iter32_grid.py','iter5_voxel.py','iter5_interval.py',
           'iter14_rank.py','iter27_planes.py','camera_symmetry.py']
    pin(OUT/'protocol.json',dict(source=digest(PAIRS/'report.json'),grid=N,files={p:digest(Path(p)) for p in files},
        scope='All 7985 reliable fitting queries only. No held query meshes. No development or formal test.',
        comparison='Known soft occupancy IoU vs fitted matched ranker. Missing triple keeps matched.',
        gate='coverage >=.95, gain >=.01 with positive paired 95% lower confidence over matched and above shuffled'))
    items,train,held=population()
    model,images,pairs,masked,ids,g,good,y=inputs()
    assert set(train).isdisjoint(held) and not set(pairs[:,0]).intersection(ids)
    p=pairs[:NFIT][good]
    assert len(p)==7985 and np.isin(p,train).all()
    data=grid(items,images,train)
    usable=data.reshape(len(items),-1).any(axis=1)
    assert not usable[held].any()
    valid=usable[p].all(1)
    state('compare')
    vis,a=rank.extract(images,p)
    x=rank.design(vis,g[:NFIT][good],a,'matched')
    base=rank.base.predict(x,model).argmax(1)
    mixed=p.copy()
    mixed[:,0]=np.roll(p[:,0],1)
    def choice(q):
        pick=base.copy()
        for start in range(0,len(q),64):
            s=slice(start,start+64)
            u=q[s]
            v=agreement(data[u[:,0]],data[u[:,1:]])
            keep=~valid[s]|~usable[u[:,0]]
            pick[s]=np.where(keep,base[s],v.argmax(1))
        return pick
    direct,null=choice(p),choice(mixed)
    truth=y[good]
    def values(k):return truth[np.arange(len(p)),k]
    before,after,control=[values(k) for k in (base,direct,null)]
    outcome=summary(before,after)
    coverage=float(valid.mean())
    ok=coverage>=.95 and outcome['delta']>=.01 and outcome['ci95'][0]>0 and after.mean()>control.mean()
    pin(OUT/'report.json',dict(status='completed',n=len(p),passed=bool(ok),measured=int(valid.sum()),
        coverage=coverage,diagnostic=outcome,shuffled=summary(before,control),oracle=float(truth.max(1).mean()),
        grid=read(OUT/'registered.json'),protocol=digest(OUT/'protocol.json')))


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
                state('completed',7985)
            except Exception:
                state('attention_required')
                raise

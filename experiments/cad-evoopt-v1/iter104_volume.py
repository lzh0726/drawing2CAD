"""Train-only screening. Expand the same volume ranker under two predicted occupancy checks."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os,fcntl
import numpy as np
import torch
from bench_manifest import digest,read
from iter2_joint import pin
from iter5_voxel import population,meshes
import iter16_kernel as k
import iter103_wide as w
from iter103_wide import WIDE,START,COUNT,NFIT,PAIRS,agreement,predictors,predict,proxy,summary,state

PRIOR=w.OUT
OUT=WIDE.parent/'wide_volume'
ARMS=('base','unrestricted','guard','shifted')
OLD='90db98356bb8ff3fec58731be22241bff3929593066bc3f6cd02d1a716ce95c2'


def choose(vol,occ,present):
    assert vol.shape==present.shape and occ.shape==(2,*vol.shape,2)
    assert np.isfinite(vol).all() and np.isfinite(occ).all()
    base=vol[:,:3].argmax(1)
    rows=np.arange(len(base))
    allow=present & present[rows,base,None] & (np.arange(vol.shape[1])>=3)
    allow &= vol>vol[rows,base,None]
    result=[base,vol.argmax(1)]
    for scores in occ:
        inc=scores-scores[rows,base][:,None]
        keep=allow & (inc.min(2)>w.MARGIN)
        keep[rows,base]=True
        result.append(np.where(keep,vol,-np.inf).argmax(1))
    return np.array(result).T


def rank(items,train,q,ids,photos):
    r=read(k.OUT/'report.json')
    assert r['passed'] and r['protocol']==digest(k.OUT/'protocol.json')
    assert read(k.OUT/'protocol.json')['script']==digest(Path('iter16_kernel.py'))
    assert digest(k.OUT/'predictions.json')==r['predictions']
    z=read(k.OUT/'predictions.json')
    assert z['kernel']==digest(k.OUT/'kernel.npz') and z['queries'][NFIT+START:]==q.tolist()
    with np.load(k.OUT/'kernel.npz',allow_pickle=False) as f:
        assert len(f['ids'])==9738 and not np.isin(f['ids'],z['queries']).any()
    _,_,model=k.source()
    db=k.old.BANK
    assert digest(db/'gallery.json')==read(db/'report.json')['gallery']
    gallery=read(db/'gallery.json')
    assert digest(k.rank.OUT/'sealed.json')==read(k.rank.OUT/'report.json')['seal']
    median=read(k.rank.OUT/'sealed.json')['median']
    geometry=np.full((len(items),7),np.nan)
    for i in train:geometry[i]=gallery[items[i]['id']] or median
    assert np.isnan(geometry[q]).all() and np.isfinite(geometry[ids]).all()
    cohort=np.column_stack((np.repeat(q,8),ids.reshape(-1,3)))
    g=geometry[cohort[:,1:]]
    estimate=np.full(len(items),np.nan)
    estimate[q]=np.asarray(z['new'][NFIT+START:])
    state('rank')
    vis,agree=k.rank.extract(photos,cohort)
    x=k.rank.design(vis,g,agree,'matched')
    state('hulls')
    cues=k.old.extra_features(photos,cohort,g,estimate)
    return k.apply_candidate(x,g,cues,estimate[cohort[:,0]],model).reshape(COUNT,24)


def blind(items,train,q,ids,photos,grid,previous):
    vol=rank(items,train,q,ids,photos)
    assert np.array_equal(vol[:,:3].argmax(1),previous)
    models=predictors()
    occ=np.empty((2,COUNT,24,2))
    for start in range(0,COUNT,12):
        rows=np.arange(start,min(start+12,COUNT))
        estimates=predict(models,photos[q[rows]])
        for j in (0,1):
            target=(rows+j)%COUNT
            block=grid[ids[target]].astype(float)/255
            occ[j,target]=np.stack([agreement(p,block) for p in estimates],axis=2)
        if start%120==0:state('forecast',start+len(rows))
    present=grid.reshape(len(grid),-1).any(1)[ids]
    picks=choose(vol,occ,present)
    assert np.array_equal(picks[:,0],previous)
    # Cross-check all three columns computed in the prior 1,840-query experiment.
    prior=read(PRIOR/'sealed.json')
    assert prior['targets']==q.tolist()
    map_to=(ids[:,None,:]==np.asarray(prior['winners'])[:,:,None])
    assert (map_to.sum(2)==1).all()
    cols=map_to.argmax(2)
    assert np.allclose(occ[:,np.arange(COUNT)[:,None],cols],prior['scores'],rtol=0,atol=1e-7)
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),targets=q.tolist(),ids=ids.tolist(),
        volume=vol.tolist(),occupancy=occ.tolist(),valid=present.tolist(),choices=picks.tolist()))


def measure(items,q,ids,previous):
    lock=read(OUT/'sealed.json')
    assert lock['protocol']==digest(OUT/'protocol.json') and lock['targets']==q.tolist() and lock['ids']==ids.tolist()
    picks=choose(np.array(lock['volume']),np.array(lock['occupancy']),np.array(lock['valid']))
    assert picks.tolist()==lock['choices'] and np.array_equal(picks[:,0],previous)
    assert digest(PAIRS/'labels.json')==read(PAIRS/'report.json')['labels']
    rows=read(PAIRS/'labels.json')[NFIT+START:]
    assert [t['i'] for t in rows]==q.tolist()
    known={(i,j):r['scores'][j] for i,r in enumerate(rows) for j in range(3)}
    assert digest(WIDE/'paired.json')==read(WIDE/'report.json')['pairs']
    older=read(WIDE/'paired.json')
    wins=read(WIDE/'sealed.json')['winners']
    for i,row in enumerate(older):
        for width,v in zip(w.WIDTHS,row,strict=True):
            assert known.setdefault((i,wins[str(width)][i]),v)==v
    todo=sorted({(i,int(j)) for i,arm in enumerate(picks) for j in arm if (i,int(j)) not in known})
    files=[(OUT/'blocks'/(str(start)+'.json'),todo[start:start+32]) for start in range(0,len(todo),32)]
    requested=sorted({int(v) for path,batch in files if not path.exists() for i,j in batch for v in (q[i],ids[i,j])})
    state('meshes',len(requested))
    refs=dict(meshes(items,requested)) if requested else {}
    assert set(refs)==set(requested)
    def metric(t):
        i,j=t
        result=proxy.poses(proxy.geom(refs[ids[i,j]]),proxy.geom(refs[q[i]]))
        return [max(result['scores']),result['odd_max']]
    h=digest(OUT/'sealed.json')
    with ThreadPoolExecutor(3) as pool:
        for n,(path,batch) in enumerate(files):
            if not path.exists():pin(path,dict(seal=h,keys=batch,values=list(pool.map(metric,batch))))
            info=read(path)
            assert info['seal']==h and info['keys']==[list(t) for t in batch]
            known.update(zip(batch,info['values'],strict=True))
            state('proxy',min((n+1)*32,len(todo)))
    scores=np.array([[known[i,j] for j in row] for i,row in enumerate(picks)])
    assert scores.shape==(COUNT,4,2) and np.isfinite(scores).all() and 0<=scores[:,:,0].min()<=scores[:,:,0].max()<=1.000001
    pin(OUT/'paired.json',scores.tolist())
    clean=scores[:,:,1].max(1)<=.005*proxy.N**2
    assert clean.sum()>=.90*COUNT
    def report(mask):
        base,unlimited,guard,shift=scores[mask,:,0].T
        main=summary(base,guard)
        neg=summary(shift,guard)
        compare=summary(unlimited,guard)
        def detail(col):
            v=scores[mask,col,0]
            c=picks[mask,col]
            def group(subset):
                d=(v-base)[subset]
                return dict(n=len(d),up=int(sum(d>1.e-6)),down=int(sum(d< -1.e-6)),
                    large_losses=int(sum(d<-.10)),contribution=float(d.sum()/len(base)))
            assert np.all((c==picks[mask,0])|(c>=3))
            return dict(near=group((c>=3)&(c<8)),far=group(c>=8))
        return dict(main=main,unrestricted=summary(base,unlimited),shifted=summary(base,shift),
            vs_unrestricted=compare,vs_shifted=neg,by_band={arm:detail(j) for j,arm in enumerate(ARMS) if j},
            passed=bool(main['delta']>=.010 and min(v['ci95'][0] for v in (main,neg,compare))>0))
    full=report(np.ones(COUNT,bool))
    filtered=report(clean)
    assert abs(full['main']['old']-read(PRIOR/'report.json')['all']['over_volume']['old'])<1e-10
    pin(OUT/'report.json',dict(n=COUNT,measurements=len(todo),status='completed',all=full,clean=filtered,
        passed=full['passed'] and filtered['passed'],metric=read(WIDE/'report.json')['metric'],
        protocol=lock['protocol'],seal=h,pairs=digest(OUT/'paired.json')))


def run():
    state('verify')
    assert digest(PRIOR/'report.json')==OLD and digest(PRIOR/'sealed.json')==read(PRIOR/'report.json')['seal']
    assert digest(PRIOR/'protocol.json')==read(PRIOR/'report.json')['protocol']
    assert all(digest(Path(n+'.py'))==v for n,v in read(PRIOR/'protocol.json')['scripts'].items())
    q,_,previous,photos,grid,_=w.sources()
    ids=np.array(read(WIDE/'sealed.json')['ids'])
    items,train,held=population()
    assert np.array_equal(q,held[START:]) and np.isin(ids,train).all()
    pin(OUT/'protocol.json',dict(prior=OLD,wide=w.SEAL,volume=digest(k.OUT/'report.json'),
        scripts={x:digest(Path(x)) for x in ['iter104_volume.py','iter103_wide.py','iter16_kernel.py',
            'iter14_rank.py','iter5_interval.py','iter5_voxel.py','iter12_width.py','iter8_rank.py']},
        arms=ARMS,n=COUNT,margin=w.MARGIN,seed=42,scope='Reused training-library queries only. No validation, test, or new fitting.',
        rule='Best kernel volume of first 3. Guard admits ranks 4-24 only when predicted score improves, grids present, both occupancy models improve >.002. Choose max volume rank score. Compare no guard and roll by one.',
        gate='All and stable rays: >=.010 over base with positive paired lower 95% vs base, unguarded, shifted. Development only.'))
    if not (OUT/'sealed.json').exists():blind(items,train,q,ids,photos,grid,previous)
    state('verify_seal')
    measure(items,q,ids,previous)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(16)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    w.OUT=OUT
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                state('completed',COUNT)
            except Exception:
                state('attention_required')
                raise

"""Does resizing before reranking still help after an existing geometric ranker? Train-internal queries only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os,fcntl
import numpy as np
import torch
from bench_manifest import read,digest
from iter5_voxel import population
from iter14_rank import PAIRS,NFIT,OUT as GEO
from iter16_kernel import OUT as VOL
from iter87_candidates import phys,s,axes,pin,meshes,option,geometry,predictors,predict,check,pick,paired
from iter5_interval import geom,shape,poses,sanity

OUT=GEO.parent/'held_rerank'
ROOTS=[(PAIRS,'0871b8f8736378de4ee23667fc5248d7d4677e32a06dfef3e91d9449f2c3a939'),
       (GEO,'20e38e9d68673ee7618dfe5218bad187d4475b22f7b7f901338b9efc51c73552'),
       (VOL,'3ec3522e20aaae26390562c92ca4c2ef0133c1d470b5ec20204a6a89507608a1')]


def inputs():
    assert all(digest(root/'report.json')==h for root,h in ROOTS)
    assert digest(GEO/'sealed.json')==read(GEO/'report.json')['seal']
    assert digest(VOL/'sealed.json')==read(VOL/'report.json')['ranking']['seal']
    assert digest(PAIRS/'neighbors.json')==read(PAIRS/'report.json')['neighbors']
    items,train,held=population()
    allrows=np.array(read(PAIRS/'neighbors.json'))
    pool=allrows[NFIT:]
    assert pool.shape==(2000,4) and np.array_equal(held,pool[:,0]) and len(set(held))==2000
    assert set(pool[:,1:].flat)<=set(train) and not set(held).intersection(allrows[:NFIT].flat)
    audit=read(OUT.parent/'pair_overlap/report.json')
    assert audit['groups']==digest(PAIRS/'neighbors.json') and not audit['shared_ids']
    assert not audit['rgb']['shared_keys'] and not audit['desc']['shared_keys']
    split=read(s.LEARN/'split.json')
    assert digest(s.LEARN/'split.json')==read(s.MODEL/'protocol.json')['split']==read(s.CAL/'table.json')['split']
    assert not set(held).intersection(split['train']+split['check'])
    g,v=read(GEO/'sealed.json'),read(VOL/'sealed.json')
    assert held.tolist()==g['queries']==v['queries'] and g['picks']['both']==v['old']
    anchors=dict(geometry=g['picks']['matched'],coarse=[0]*2000,volume=v['new'])
    assert all(len(t)==2000 and set(t)<={0,1,2} for t in anchors.values())
    return items,pool.tolist(),anchors


def choose(a,first):
    order=[first]+[k for k in range(3) if k!=first]
    return order[pick([a[k] for k in order])]


def blind(items,pool,blobs,anchors):
    models=predictors()
    check(models)
    grid=np.load(s.NEW,mmap_mode='r',allow_pickle=False)
    valid=grid.reshape(len(grid),-1).any(1)
    assert not valid[np.array(pool)[:,0]].any()
    photos=s.features()
    lock=digest(OUT/'protocol.json')
    def one(i,forecasts):
        q,*peers=pool[i]
        if not valid[peers].all():return dict(i=i,edits=[None]*3,choices=None)
        target=axes.stretch.widths(items[q],photos[q,0])
        opts=[]
        for j in peers:
            w=axes.stretch.widths(items[j],photos[j,0])
            p=axes.stretch.original(blobs[j],photos[j,0])
            opts.append(option((p,w),grid[j],target,*geometry(blobs[j]),forecasts,False))
        old,new,edits=zip(*opts)
        return dict(i=i,edits=edits,choices={k:[choose(old,x[i]),choose(new,x[i])] for k,x in anchors.items()})
    rows=[]
    with ThreadPoolExecutor(3) as workers:
        for start in range(0,len(pool),12):
            block=pool[start:start+12]
            f=OUT/'blind'/f'{start:04d}.json'
            if not f.exists():
                z=predict(models,photos[[g[0] for g in block]])
                batch=list(workers.map(one,range(start,start+len(block)),zip(*z,strict=True)))
                pin(f,dict(protocol=lock,rows=batch))
            entry=read(f)
            assert entry['protocol']==lock and [r['i'] for r in entry['rows']]==list(range(start,start+len(block)))
            rows.extend(entry['rows'])
            phys.state('fit',len(rows))
    assert sum(r['choices'] is None for r in rows)==71
    pin(OUT/'sealed.json',dict(protocol=lock,rows=rows))


def score(items,pool,blobs):
    assert digest(PAIRS/'labels.json')==read(PAIRS/'report.json')['labels']
    records=read(PAIRS/'labels.json')[NFIT:]
    assert [r['i'] for r in records]==[r[0] for r in pool]
    labels=np.array([r['scores'] for r in records])
    old=labels[:,:,0]
    clean=labels[:,:,1].max(1)<=.005*read(PAIRS/'protocol.json')['pose_grid']**2
    seal=read(OUT/'sealed.json')
    assert seal['protocol']==digest(OUT/'protocol.json') and len(seal['rows'])==len(pool)
    rows=seal['rows']
    changed=[i for i,r in enumerate(rows) if any(r['edits'])]
    phys.state('reference',len(changed))
    targets=[pool[i][0] for i in changed]
    assert set(targets).isdisjoint(blobs)
    refs=dict(meshes(items,targets))
    stamp=digest(OUT/'sealed.json')
    def one(i):
        f=OUT/'scores'/f'{i}.json'
        if not f.exists():
            q,*peers=pool[i]
            y=geom(refs[q])
            scores=old[i].copy()
            odd=0
            for k,(j,edit) in enumerate(zip(peers,rows[i]['edits'],strict=True)):
                if edit is None:continue
                c,_=geometry(blobs[j])
                a=shape((geom(blobs[j])[0][0]-c)*edit[0]+c)
                r=poses(((a[0][0]+edit[1],a[0][1]),*a[1:]),y)
                scores[k]=max(r['scores'])
                odd=max(odd,r['odd_max'])
            pin(f,dict(i=i,seal=stamp,scores=scores.tolist(),odd=odd))
        v=read(f)
        assert v['i']==i and v['seal']==stamp
        return v
    now=old.copy()
    odd=0
    with ThreadPoolExecutor(3) as workers:
        for n,r in enumerate(workers.map(one,changed),1):
            now[r['i']]=r['scores']
            odd+=int(r['odd']>0)
            if n%12==0:phys.state('proxy',n)
    pin(OUT/'paired.json',dict(original=old.tolist(),fitted=now.tolist(),clean=clean.tolist()))
    return rows,old,now,clean,odd



def summarize(pool,anchors,rows,old,now,clean,odd):
    assert old.shape==now.shape==(2000,3)
    assert all(np.isfinite(x).all() and x.min()>=0 and x.max()<=1.000001 for x in (old,now))
    results={}
    ix=np.arange(len(pool))
    for k,start in anchors.items():
        original,after=np.array([r['choices'][k] if r['choices'] else [start[i]]*2 for i,r in enumerate(rows)]).T
        sel=np.asarray(start)
        groups=np.asarray(pool)[ix,1+sel]
        vals=np.stack([old[ix,sel],now[ix,sel],old[ix,original],now[ix,after]],1)
        def compare(mask):
            arm=vals[mask]
            out=paired(arm[:,:3],np.repeat(arm[:,3:],3,axis=1),groups[mask])
            return dict(n=len(arm),means=arm.mean(0).tolist(),over_base=out['raw'],over_fit=out['translated'],
                        over_rank=out['scaled'],switches=int((after[mask]!=sel[mask]).sum()))
        results[k]=dict(all=compare(ix),clean=compare(clean))
    passed=not odd and all(z['over_base']['delta']>=.005 and z['over_fit']['delta']>=.003 and
                all(z['over_'+name]['ci95'][0]>0 for name in ('base','fit','rank')) for z in results['geometry'].values())
    return dict(passed=bool(passed),odd=odd,results=results,skipped=sum(r['choices'] is None for r in rows))


def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    sanity()
    items,pool,anchors=inputs()
    pin(OUT/'protocol.json',dict(roots=[h for _,h in ROOTS],anchors=anchors,pool=pool,
        scripts={k:digest(Path(k+'.py')) for k in ('iter89_held','iter87_candidates','iter85_axes','iter66_voted','iter5_interval','iter79_large')},
        scope='Train-internal 2000 queries. Missing grids keep prior anchor. No pre-filtering of anchor by cut; all three check for cuts.',
        arms=['base','fit_anchor','rank_only','fit_rank'],
        gate='Primary matched geometry. All plus clean: gains >=.005 over base, >=.003 over fit, grouped 95% low positive vs all controls. Zero new odd cases.'))
    phys.state('sources')
    blobs=dict(meshes(items,sorted({j for _,*p in pool for j in p})))
    if not (OUT/'sealed.json').exists():blind(items,pool,blobs,anchors)
    result=summarize(pool,anchors,*score(items,pool,blobs))
    pin(OUT/'report.json',dict(n=len(pool),status='completed',protocol=digest(OUT/'protocol.json'),seal=digest(OUT/'sealed.json'),
        pairs=digest(OUT/'paired.json'),**result))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(16)
    phys.OUT=OUT
    for folder in ('blind','scores'):(OUT/folder).mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                phys.state('verify')
                run()
                phys.state('completed',2000)
            except Exception:
                phys.state('attention_required')
                raise

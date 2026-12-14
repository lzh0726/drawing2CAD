"""Can dimension fitting make a second or third neighbor a better answer? Training screen only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fcntl,os
import numpy as np
import torch
from bench_manifest import digest,read
from iter58_bound import registered
from iter14_rank import PAIRS
from iter66_voted import predictors,predict,check,select
from iter77_datum import geometry,meshes
from iter73_physical import phys,s,pin
from iter85_transfer import population,OUT as OLD,axes
from iter5_interval import geom,shape,poses,sanity
from iter79_large import paired

OUT=OLD.parent/'resize_pool'
SOURCE='656de2d778101062141f09ed01e0354678c743500d52f7a6ce92f1d4a28d82c8'
LABELS='82efe356c89eb73fa58cac955ec05a904ca162439ce429976b8cb228a10d0234'
ARMS=('first','first_fit','rank_only','fit_rank')


def inputs():
    assert digest(OLD/'report.json')==SOURCE
    prev=read(OLD/'report.json')
    assert digest(OLD/'sealed.json')==prev['seal'] and digest(OLD/'protocol.json')==prev['protocol']
    assert all(digest(Path(k+'.py'))==v for k,v in read(OLD/'protocol.json')['scripts'].items())
    items,sample=population()
    assert sample==read(OLD/'protocol.json')['sample']
    table,_=registered()
    indices=[t['index'] for t in sample]
    groups=table[indices].tolist()
    assert all([t['q'],t['j']]==v[:2] for t,v in zip(sample,groups,strict=True))
    return items,groups,[v['edits'][1] for v in read(OLD/'sealed.json')['rows']]


def pick(features):
    a=np.array(features)
    assert a.shape==(3,4) and np.isfinite(a).all()
    gain=np.min(a[:,2:]-a[0,2:],axis=1)
    eligible=(a[:,:2]<a[0,:2]).all(1)&(gain>.002)
    return int(np.argmax(np.where(eligible,gain,0.)))


def option(asset,grid,observed,c,d,forecast,skip_cut):
    p,w=asset
    jac=axes.stretch.spans(p)
    def rank(widths,z):
        residual=np.abs(widths-observed)
        err=[float(residual[ix].mean()) for ix in (axes.stretch.FIT,axes.stretch.CHECK)]
        return err+[float(s.train.agreement(est[None],z[None,None].astype(float)/255)[0,0]) for est in forecast]
    old=rank(w,grid)
    x=axes.stretch.fit(jac,observed,w)
    if x is None:return old,old,None
    new=axes.stretch.spans(p*x)
    if not axes.stretch.accept(jac,new,observed,w):return old,old,None
    if not np.array_equal(axes.stretch.measure(p),grid):return old,old,None
    _,edit=axes.proposal(p,grid,c,d,x,forecast)
    if edit is None or (not skip_cut and select(grid,*forecast)):return old,old,None
    trial=axes.stretch.measure(p*x)
    updated=rank(w+(new-jac).sum(-1),trial)
    return old,updated,edit


def choose(items,groups,blobs,existing):
    models=predictors()
    check(models)
    photo=s.features()
    grid=np.load(s.NEW,mmap_mode='r',allow_pickle=False)
    lock=digest(OUT/'protocol.json')
    def one(i,forecast):
        q,*peers=groups[i]
        target=axes.stretch.widths(items[q],photo[q,0])
        variants=[]
        for n,j in enumerate(peers):
            w=axes.stretch.widths(items[j],photo[j,0])
            p=axes.stretch.original(blobs[j],photo[j,0])
            variants.append(option((p,w),grid[j],target,*geometry(blobs[j]),forecast,n==0))
        orig,after,edits=zip(*variants)
        assert edits[0]==existing[i]
        return dict(i=i,edits=edits,original=orig,final=after,old_rank=pick(orig),new_rank=pick(after))
    rows=[]
    with ThreadPoolExecutor(3) as pool:
        for start in range(0,len(groups),12):
            part=groups[start:start+12]
            path=OUT/'blind'/f'{start:04d}.json'
            if not path.exists():
                z=predict(models,photo[[a[0] for a in part]])
                batch=list(pool.map(one,range(start,start+len(part)),zip(*z,strict=True)))
                pin(path,dict(protocol=lock,rows=batch))
            entry=read(path)
            assert entry['protocol']==lock and [r['i'] for r in entry['rows']]==list(range(start,start+len(part)))
            rows.extend(entry['rows'])
            phys.state('fit',len(rows))
    pin(OUT/'sealed.json',dict(protocol=lock,rows=rows))


def evaluate(items,groups,blobs):
    lock=read(OUT/'sealed.json')
    rows=lock['rows']
    assert lock['protocol']==digest(OUT/'protocol.json') and len(rows)==len(groups)
    assert all(i==r['i'] and r['new_rank']==pick(r['final']) and r['old_rank']==pick(r['original']) for i,r in enumerate(rows))
    # Cached original labels and target meshes are consulted only after final selection.
    assert digest(PAIRS/'labels.json')==read(PAIRS/'report.json')['labels']==LABELS
    labels={int(t['i']):t['scores'] for t in read(PAIRS/'labels.json')}
    old=np.array([labels[q] for q,*_ in groups])[:,:,0]
    needs=[i for i,r in enumerate(rows) if any(r['edits'])]
    phys.state('reference',len(needs))
    blobs.update(meshes(items,sorted({groups[i][0] for i in needs}-blobs.keys())))
    def one(i):
        path=OUT/'scores'/f'{i}.json'
        if not path.exists():
            q,*peers=groups[i]
            target=geom(blobs[q])
            scores=old[i].copy()
            odd=0
            for j,(k,edit) in enumerate(zip(peers,rows[i]['edits'],strict=True)):
                if edit is None:continue
                v=geom(blobs[k])[0][0]
                c,_=geometry(blobs[k])
                x,move=edit
                a=shape((v-c)*x+c)
                a=((a[0][0]+move,a[0][1]),*a[1:])
                out=poses(a,target)
                scores[j]=max(out['scores'])
                odd=max(odd,out['odd_max'])
            pin(path,dict(i=i,scores=scores.tolist(),odd=odd))
        return read(path)
    now=old.copy()
    odd=0
    with ThreadPoolExecutor(3) as pool:
        for n,r in enumerate(pool.map(one,needs),1):
            now[r['i']]=r['scores']
            odd+=int(r['odd']>0)
            if n%10==0:phys.state('proxy',n)
    pin(OUT/'paired.json',dict(original=old.tolist(),fitted=now.tolist()))
    return summarize(groups,rows,old,now,odd)


def summarize(groups,rows,old,now,odd):
    assert old.shape==now.shape==(2048,3) and all(np.isfinite(a).all() and a.min()>=0 and a.max()<=1.000001 for a in (old,now))
    ns=np.arange(len(groups))
    before=np.array([r['old_rank'] for r in rows])
    after=np.array([r['new_rank'] for r in rows])
    values=[old[:,0],now[:,0],old[ns,before],now[ns,after]]
    ids=[g[1] for g in groups]
    deltas={}
    for i,j in [(0,1),(0,2),(0,3),(1,3),(2,3)]:
        def triple(v):return np.repeat(v[:,None],3,axis=1)
        deltas[ARMS[j]+'_vs_'+ARMS[i]]=paired(triple(values[i]),triple(values[j]),ids)['raw']
    weak=np.array([r['new_rank']!=0 and r['edits'][r['new_rank']] is not None for r in rows])
    d=values[3]-values[1]
    primary=deltas['fit_rank_vs_first_fit']
    passed=not odd and primary['ci95'][0]>0 and primary['delta']>=.003 and deltas['fit_rank_vs_rank_only']['ci95'][0]>0
    return dict(n=len(groups),passed=bool(passed),odd=odd,adjusted=np.sum([[x is not None for x in r['edits']] for r in rows],0).tolist(),
        means=dict(zip(ARMS,map(float,map(np.mean,values)))),comparisons=deltas,old_rank=np.bincount(before,minlength=3).tolist(),
        new_rank=np.bincount(after,minlength=3).tolist(),changed_to_fitted_peer=int(weak.sum()),contribution_fitted_peer=float(d[weak].sum()/len(groups)),
        diagnostic=dict(best_original=float(old.max(1).mean()),best_fitted=float(now.max(1).mean()),
                    best_union=float(np.maximum(old,now).max(1).mean()),best_plus_two=float(np.maximum(now[:,0],now[:,1:].max(1)).mean()-now[:,0].mean())))


def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    sanity()
    assert pick([[2,2,.6,.5],[1,1,.62,.51],[1,3,.7,.8]])==1
    assert pick([[2,2,.6,.5],[1,1,.62,.5],[3,1,.7,.8]])==0
    items,groups,existing=inputs()
    pin(OUT/'protocol.json',dict(source=SOURCE,groups=groups,labels=LABELS,arms=ARMS,
        scripts={k:digest(Path(k+'.py')) for k in ('iter87_candidates','iter85_axes','iter85_transfer','iter5_interval','iter58_bound')},
        scope='Training only. Same 2048 no-cut first peers. All in native poses to isolate resizing before ranking.',
        decision='Require smaller caliper errors on both split parts than the first and gains >.002 from both material forecasts. Choose largest minimum predicted gain.',
        gate='Grouped lower95 >0 over fitting first only and over reranking only. Mean >=.003 over fitting first. Zero odd rays on new meshes. Diagnostic only.'))
    phys.state('sources')
    blobs=dict(meshes(items,sorted({j for _,*peers in groups for j in peers})))
    if not (OUT/'sealed.json').exists():choose(items,groups,blobs,existing)
    results=evaluate(items,groups,blobs)
    pin(OUT/'report.json',dict(status='completed',protocol=digest(OUT/'protocol.json'),seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json'),**results))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(15)
    phys.OUT=OUT
    for folder in ('blind','scores'):(OUT/folder).mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                phys.state('verify')
                run()
                phys.state('completed',2048)
            except Exception:
                phys.state('attention_required')
                raise

"""Separate a genuine feature correction from box changes and grid registration effects."""
import os,fcntl,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from iter49_compare import OUT as SRC,MODEL,NEW,D,read,pin,digest,publish,features,train,connected,bounds,shift,summary,prior
from iter39_align import aligned

OUT=SRC.parent/'shift_free'


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def kind(a,b):
    if not .70*a.sum()<=b.sum()<=1.30*a.sum():return 'volume'
    if not connected(a>0) or not connected(b>0):return 'components'
    return 'interior' if bounds(a)==bounds(b) else 'box'


def propose(args):
    a,h=args
    (box,before,after),_=shift.optimum(a,h)
    if not box or after<=before+.002:return None,'keep'
    k=kind(a,shift.edit(a,box))
    return (box if k in ('interior','box') else None),k


def check():
    a=np.zeros((32,)*3)
    a[3:22,4:18,7:19]=1
    a[9:12,4:18,19:24]=1
    assert kind(a,a)=='interior' and propose((a,a))==(None,'keep')
    b=shift.edit(a,(0,1,6,15,2))
    box,k=propose((a,b))
    assert k=='interior' and np.array_equal(shift.edit(a,box),b)
    c=shift.edit(a,(0,1,21,27,2))
    assert kind(a,c)=='box'
    d=a.copy()
    d[13]=0
    assert kind(a,d)=='components'
    assert kind(a,a*.5)=='volume'
    v=aligned(a[None],np.array([[a,b,c]]))[0]
    assert abs(v[0]-1)<1.e-8 and max(v[1:])<1


@torch.inference_mode()
def select(grid,pairs,pool):
    model=train.Network()
    model.load_state_dict(torch.load(MODEL/'network.pt',map_location='cpu',weights_only=True))
    model.eval()
    photos=torch.from_numpy(features())
    rows=[]
    for start in range(0,len(pairs),12):
        if start%600==0:state('blind',start)
        p=pairs[start:start+12]
        a=grid[p[:,1]].astype('float64')/255
        def decisions(swap):
            pred=model(train.lift(photos[p[:,0]],permuted=swap)).sigmoid().numpy()
            assert np.isfinite(pred).all()
            return list(pool.map(propose,zip(a,pred)))
        for (i,j),(s,k),(z,_) in zip(p,decisions(False),decisions(True)):
            rows.append(dict(q=int(i),candidate=int(j),box=s,kind=k,shuffled=z))
    pin(OUT/'blind.json',dict(protocol=digest(OUT/'protocol.json'),rows=rows))


def diagnostic(args):
    a,t,row,earlier=args
    (oracle,base,upper),_=shift.optimum(a,t)
    observed=shift.edit(a,row['box'])
    negative=shift.edit(a,row['shuffled'])
    previous=shift.edit(a,earlier['normal']['shift'])
    winner=shift.edit(a,oracle)
    score=lambda x:prior.verify(x,t)
    raw=[base,score(observed),score(negative),score(previous),upper]
    assert max(raw)<=upper+1.e-7
    category=kind(a,winner) if oracle else 'keep'
    return raw,category,observed,negative,winner


def assess(pairs,grid,pool,previous):
    receipt=read(OUT/'blind.json')
    assert receipt['protocol']==digest(OUT/'protocol.json')
    rows=receipt['rows']
    assert [[r['q'],r['candidate']] for r in rows]==pairs.tolist()
    fixed,centered,tags=[],[],[]
    for start in range(0,len(rows),24):
        if start%1200==0:state('audit',start)
        p=pairs[start:start+24]
        a,t=[grid[v].astype('float64')/255 for v in [p[:,1],p[:,0]]]
        old=previous[start:start+len(p)]
        results=list(pool.map(diagnostic,zip(a,t,rows[start:start+len(p)],old)))
        raw,cat,obs,neg,upper=zip(*results)
        fixed.extend(raw)
        tags.extend(cat)
        actual=aligned(t,np.stack([a,obs,neg],axis=1))
        z=aligned(t,np.stack([upper,upper,upper],axis=1))[:,0]
        centered.extend(np.column_stack([actual,z]))
    b,n,s,old,u=np.asarray(fixed).T
    x,y,z,w=np.asarray(centered).T
    assert len(b)==7714 and np.isfinite(centered).all() and np.isfinite(fixed).all()
    prev=read(SRC/'report.json')['metrics']
    assert summary(b,u)==prev['upper'] and summary(b,old)==prev['shift']
    def groups(labels,delta,moved):
        labels=np.asarray(labels)
        return {k:dict(n=int((labels==k).sum()),contribution=float(np.mean((labels==k)*delta)),
            aligned_contribution=float(np.mean((labels==k)*moved))) for k in sorted(set(labels.tolist()))}
    kinds=[r['kind'] for r in rows]
    out=dict(fixed=summary(b,n),centered=summary(x,y),shuffled=summary(b,s),centered_shuffle=summary(x,z),
        versus_shuffle=summary(s,n),aligned_versus_shuffle=summary(z,y),versus_stable=summary(old,n),
        interior_only=summary(b,np.where(np.array(kinds)=='interior',n,b)),
        upper=summary(b,u),rechecked_winners=summary(x,w))
    passed=all(out[k]['delta']>=.010 and out[k]['ci95'][0]>0 for k in ('fixed','centered'))
    passed=passed and all(out[k]['ci95'][0]>0 for k in ('versus_shuffle','aligned_versus_shuffle','versus_stable'))
    pin(OUT/'report.json',dict(n=len(b),status='completed',passed=bool(passed),metrics=out,
        blind=digest(OUT/'blind.json'),protocol=receipt['protocol'],
        predicted=groups(kinds,n-b,y-x),diagnostic=groups(tags,u-b,w-x)))


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    state('verify')
    check()
    assert digest(SRC/'report.json')=='d70f13232d7d586dd1169032c04a3edf1170a9fe984164ecb6cc0a2c71768ee0'
    r=read(SRC/'report.json')
    cfg=read(SRC/'protocol.json')
    assert r['protocol']==digest(SRC/'protocol.json') and r['blind']==digest(SRC/'blind.json')
    assert cfg['script']==digest(Path('iter49_compare.py')) and cfg['shift']==digest(Path('iter47_shift.py'))
    assert cfg['model']==digest(MODEL/'report.json') and digest(MODEL/'network.pt')==read(MODEL/'report.json')['fit']['weights']
    assert digest(NEW)==read(D/'report.json')['grid']['grid']
    previous=read(SRC/'blind.json')['rows']
    pairs=np.array([[r['q'],r['candidate']] for r in previous])
    assert len(pairs)==7714 and len(set(pairs[:,0]))==7714
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),align=digest(Path('iter39_align.py')),
        source=digest(SRC/'report.json'),population='Same 7714 fit pairs. No new model, score or geometry labels before seal.',
        method='One 1..3 slice move, predicted gain >.002, connected before/after, volume ratio 0.70..1.30. Report box retention separately.',
        gate='Fixed and center/inertia resampled IoU gains >=.010 and lower95 positive each. Beat shuffled on both and former stable on fixed with lower95 positive.'))
    grid=np.load(NEW,mmap_mode='r',allow_pickle=False)
    with ThreadPoolExecutor(max_workers=5) as pool:
        if not (OUT/'blind.json').exists():select(grid,pairs,pool)
        assess(pairs,grid,pool,previous)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(15)
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                state('completed',7714)
            except Exception:
                state('attention_required')
                raise

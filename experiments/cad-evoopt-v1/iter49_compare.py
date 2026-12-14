"""Fit-only geometry screen: new occupancy predictor, same slot versus an internal shift."""
import fcntl,os,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import iter46_screen as prior
import iter47_shift as shift
from iter44_train import OUT as MODEL,train
from iter45_screen import read,pin,publish,digest,NEW,D,features,connected,visible
from iter14_rank import PAIRS,NFIT,summary

OUT=MODEL.parent/'internal_shift'


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def bounds(a):
    return [(int(idx[0]),int(idx[-1])) for i in range(3)
        for idx in [np.flatnonzero(np.moveaxis(a,i,0).reshape(len(a),-1).any(1))]]


def propose(pair):
    a,h,fg=pair
    slot,guard=prior.proposal(a,h,fg)
    _,(box,old,new)=shift.optimum(a,h)
    if box is not None:
        b=shift.edit(a,box)
        if new<=old+.002 or not connected(a>0) or not connected(b>0) or bounds(a)!=bounds(b):
            box=None
    return dict(shift=box,slot=slot,guarded=slot if guard else None)


def check():
    a=np.zeros((32,)*3)
    a[2:28,5:18,3:10]=1
    a[2:12,5:18,10:17]=1
    b=a.copy()
    b[12:14,5:18,10:17]=1
    got=propose((a,b,b))['shift']
    assert got is not None and np.array_equal(shift.edit(a,got),b)
    assert not any(propose((a,a,a)).values())
    assert bounds(a)==bounds(b)
    c=b.copy()
    c[14:29,5:18,10:17]=1
    assert bounds(c)!=bounds(b)
    prior.check()


@torch.inference_mode()
def select(pairs,grid,pool):
    net=train.Network()
    net.load_state_dict(torch.load(MODEL/'network.pt',weights_only=True,map_location='cpu'))
    net.eval()
    photos=torch.from_numpy(features())
    rows=[]
    for start in range(0,len(pairs),12):
        if start%600==0:state('blind',start)
        p=pairs[start:start+12]
        a=grid[p[:,1]].astype('float64')/255
        def estimate(swapped):
            x=train.lift(photos[p[:,0]],permuted=swapped)
            h=net(x).sigmoid().numpy().astype('float64')
            assert np.isfinite(h).all()
            return list(pool.map(propose,zip(a,h,visible(x))))
        normal=estimate(False)
        shuffled=estimate(True)
        for (q,c),pos,neg in zip(p,normal,shuffled):
            rows.append(dict(q=int(q),candidate=int(c),normal=pos,shuffled=neg))
    pin(OUT/'blind.json',dict(protocol=digest(OUT/'protocol.json'),rows=rows))


def evaluate(args):
    a,t,row,old=args
    free,stable=shift.optimum(a,t)
    base=prior.verify(a,t)
    assert abs(free[1]-base)<1.e-8 and free[2]>=stable[2]-1.e-8
    values=dict(base=base,upper=free[2],stable_upper=stable[2],former=prior.verify(prior.edit(a,old['plain']),t))
    for mode,prefix in [('normal',''),('shuffled','swapped_')]:
        for action,box in row[mode].items():
            edited=shift.edit(a,box) if action=='shift' else prior.edit(a,box)
            score=prior.verify(edited,t)
            if action=='shift':assert score<=stable[2]+1.e-7
            values[prefix+action]=score
    return values


def assess(pairs,grid,pool,former):
    locked=read(OUT/'blind.json')
    assert locked['protocol']==digest(OUT/'protocol.json')
    rows=locked['rows']
    assert [[r['q'],r['candidate']] for r in rows]==pairs.tolist()
    values=[]
    for start in range(0,len(pairs),48):
        if start%1200==0:state('evaluate',start)
        block=[(grid[c].astype('float64')/255,grid[q].astype('float64')/255,rows[i],former[i])
            for i,(q,c) in enumerate(pairs[start:start+48],start)]
        values.extend(pool.map(evaluate,block))
    v={k:np.array([r[k] for r in values]) for k in values[0]}
    assert len(values)==7714 and all(np.isfinite(x).all() for x in v.values())
    metrics={k:summary(v['base'],x) for k,x in v.items() if k!='base'}
    assert metrics['former']==read(prior.OUT/'report.json')['metrics']['plain']
    comparisons={}
    passed={}
    for k in ('shift','slot'):
        other=summary(v['swapped_'+k],v[k])
        comparisons[k+'_over_swapped']=other
        passed[k]=bool(metrics[k]['delta']>=.010 and metrics[k]['ci95'][0]>0 and other['ci95'][0]>0)
    comparisons['slot_over_former']=summary(v['former'],v['slot'])
    passed['slot'] &= comparisons['slot_over_former']['ci95'][0]>0
    edits={k:sum(r['normal'][k] is not None for r in rows) for k in ('shift','slot','guarded')}
    pin(OUT/'report.json',dict(status='completed',passed=passed,protocol=locked['protocol'],
        n=len(values),metrics=metrics,comparisons=comparisons,changed=edits,blind=digest(OUT/'blind.json')))


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    state('verify')
    check()
    cfg=read(prior.OUT/'protocol.json')
    old=read(prior.OUT/'report.json')
    assert old['protocol']==digest(prior.OUT/'protocol.json') and old['blind']==digest(prior.OUT/'blind.json')
    assert cfg['script']==digest(Path('iter46_screen.py')) and cfg['optimizer']==digest(Path('iter46_exact.py'))
    assert all(digest(Path(k))==h for k,h in read(prior.prev.OUT/'protocol.json')['scripts'].items())
    r=read(MODEL/'report.json')
    assert r['passed'] and digest(MODEL/'network.pt')==r['fit']['weights']
    assert digest(NEW)==read(D/'report.json')['grid']['grid']
    former=read(prior.OUT/'blind.json')['rows']
    pairs=np.array([[z['q'],z['candidate']] for z in former])
    assert digest(PAIRS/'neighbors.json')==read(PAIRS/'report.json')['neighbors']
    groups=np.array(read(PAIRS/'neighbors.json'))
    assert len(pairs)==7714 and np.array_equal(pairs,groups[:NFIT][np.isin(groups[:NFIT,0],pairs[:,0]),:2])
    assert not np.isin(pairs,groups[NFIT:,0]).any()
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),shift=digest(Path('iter47_shift.py')),
        model=digest(MODEL/'report.json'),source=digest(prior.OUT/'report.json'),
        edits='One 1..3 cell shift with stable sections >=.97 soft IoU, bbox fixed. Independently replay previous slot rule. Require gain >.002 and connectivity. No best-arm selection per case.',
        gate='Each arm gain >=.010 and lower95 positive vs unedited and scrambled. Slot also lower95 positive over earlier predictor. No automatic promotion.'))
    grid=np.load(NEW,mmap_mode='r',allow_pickle=False)
    with ThreadPoolExecutor(max_workers=6) as pool:
        if not (OUT/'blind.json').exists():select(pairs,grid,pool)
        assess(pairs,grid,pool,former)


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

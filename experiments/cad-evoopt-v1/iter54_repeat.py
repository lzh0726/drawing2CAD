"""Sequential cuboid removal using a two-of-three vote, on training pairs only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os,time,fcntl
import numpy as np
import torch
import iter53_cut as prev
from iter53_cut import s,prior,publish,digest,pin,read,aligned,summary,connected

OUT=prev.OUT.parent/'repeat_cut'
OLD='58cc3a1c7c7e73869cf6817534f501812928f693665d1a3fdf3f94ce5d155710'


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def vote(a,boxes):
    # The majority mask is a union of at most three pairwise cuboid intersections.
    b=a
    for j,u in enumerate(boxes):
        if u is None:continue
        for v in boxes[:j]:
            if v is None:continue
            lo=np.maximum(u[:3],v[:3])
            hi=np.minimum(u[3:],v[3:])
            if np.all(lo<hi):b=prior.edit(b,[*lo,*hi])
    return b


def first(a,boxes):
    b=vote(a,boxes)
    return b if .01-1.e-7<=1.-b.sum()/a.sum()<=.30+1.e-7 and connected(b>0) else a


def propose(a,p,q):
    boxes=[]
    for est in (p,q):
        box,before,after=prior.optimum(a,est)
        if box is None or after<=before+.002 or not connected(prior.edit(a,box)>0):box=None
        boxes.append(box)
    c,before,after=s.optimize(a,np.maximum(p,q),False)
    if c is not None and after>before+.002:
        b=prior.edit(a,c)
        if connected(b>0) and min(prior.verify(b,t)-prior.verify(a,t) for t in (p,q))>.002:
            boxes.append(c)
    return [list(map(int,k)) for k in boxes if k is not None]


def more(args):
    a,mass,p,q=args
    steps=[]
    for _ in range(2):
        boxes=propose(a,p,q)
        b=vote(a,boxes)
        if not .01-1.e-7<=1.-b.sum()/a.sum()<=.30+1.e-7:break
        if b.sum()<mass*(.7-1.e-7) or not connected(b>0):break
        if min(prior.verify(b,t)-prior.verify(a,t) for t in (p,q))<=.002:break
        steps.append(boxes)
        a=b
    return steps


def apply(a,steps):
    for boxes in steps:a=vote(a,boxes)
    return a


def check():
    a=np.zeros((32,)*3)
    a[2:22,2:22,2:22]=1.
    t=[2,3,0,6,7,32]
    u=[16,15,0,20,19,32]
    v=[2,16,0,7,20,32]
    b=first(a,[t,t,None])
    assert np.array_equal(b,prior.edit(a,t)) and np.array_equal(first(a,[t,u,None]),a)
    target=prior.edit(prior.edit(b,u),v)
    steps=more((b,a.sum(),target,target))
    assert len(steps)==2 and np.array_equal(apply(b,steps),target)
    assert more((b,a.sum(),target,b))==[]
    assert more((b,b.sum()/.70,target,target))==[]
    rng=np.random.default_rng(42)
    for _ in range(32):
        g=rng.random(a.shape)
        boxes=[np.r_[rng.integers(0,16,3),rng.integers(16,32,3)] for _ in range(3)]
        brute=np.median(np.stack([prior.edit(g,t) for t in boxes]),axis=0)
        assert np.array_equal(vote(g,boxes),brute)


@torch.inference_mode()
def select(items,grid):
    def model(folder):
        m=s.train.Network()
        m.load_state_dict(torch.load(folder/'network.pt',map_location='cpu',weights_only=True))
        return m.eval()
    m,n=model(s.LEARN),model(s.MODEL)
    table=np.array(read(s.CAL/'table.json')['values'])
    photos=torch.from_numpy(s.features())
    modified=[]
    for i,r in enumerate(items):
        a=grid[r['candidate']].astype(float)/255
        if not np.array_equal(a,first(a,r['first'])):
            modified.append(i)
            r['extra']=True
    assert len(modified)>=2482
    with ThreadPoolExecutor(5) as pool:
        for start in range(0,len(modified),12):
            if start%240==0:state('repeat',start)
            rows=[items[i] for i in modified[start:start+12]]
            a=grid[[r['candidate'] for r in rows]].astype(float)/255
            b=[first(x,r['first']) for x,r in zip(a,rows)]
            for label in ('same','shuffle'):
                x=s.train.lift(photos[[r['q'] for r in rows]],permuted=label=='shuffle')
                p=s.correct(m(x).sigmoid().numpy()*255,table).astype(float)/255
                q=n(x).sigmoid().numpy().astype(float)
                assert np.isfinite(p).all() and np.isfinite(q).all()
                for r,steps in zip(rows,pool.map(more,zip(b,a.sum((1,2,3)),p,q))):r[label]=steps
    pin(OUT/'blind.json',dict(protocol=digest(OUT/'protocol.json'),rows=items))


def assess(grid,items):
    sealed=read(OUT/'blind.json')
    assert sealed['protocol']==digest(OUT/'protocol.json')
    fixed,scaled=[],[]
    rows=sealed['rows']
    assert len(rows)==len(items)==7714
    for start in range(0,len(items),24):
        if start%1200==0:state('grid',start)
        arms=[]
        block=rows[start:start+24]
        for i,r in enumerate(block,start):
            assert all(r[k]==items[i][k] for k in ('q','candidate','first'))
            a=grid[r['candidate']].astype(float)/255
            b=first(a,r['first'])
            c,d=[apply(b,r[k]) for k in ('same','shuffle')]
            assert min(c.sum(),d.sum())>=(.70-1.e-7)*a.sum()
            arms.append([a,b,c,d])
        t=grid[[r['q'] for r in block]].astype(float)/255
        m=np.asarray(arms)
        fixed.extend(s.train.agreement(t,m))
        scaled.extend(np.column_stack([aligned(t,m[:,:3]),aligned(t,m[:,[3,1,2]])[:,0]]))
    state('statistics',len(rows))
    metrics={}
    passed=True
    for label,vals in [('fixed',fixed),('aligned',scaled)]:
        before,once,repeat,shuffle=np.asarray(vals).T
        old=read(prev.OUT/'report.json')['metrics'][label]['majority']
        assert abs(once.mean()-old['new'])<1.e-8 and abs(before.mean()-old['old'])<1.e-8
        a,b,c=[summary(t,repeat) for t in [before,once,shuffle]]
        metrics[label]=dict(over_original=a,over_once=b,over_shuffle=c)
        passed &= a['delta']>=.010 and min(k['ci95'][0] for k in [a,b,c])>0
    counts={k:[sum(len(r[k])==i for r in rows) for i in range(3)] for k in ('same','shuffle')}
    pin(OUT/'report.json',dict(status='completed',passed=bool(passed),n=len(rows),metrics=metrics,
        first_changes=sum('extra' in r for r in rows),extra_steps=counts,protocol=sealed['protocol'],blind=digest(OUT/'blind.json')))


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    state('verify')
    check()
    assert digest(prev.OUT/'report.json')==OLD
    assert digest(prev.OUT/'protocol.json')==read(prev.OUT/'report.json')['protocol']
    assert digest(s.NEW)==read(s.D/'report.json')['grid']['grid']
    assert digest(s.LEARN/'network.pt')=='f8dcc27546e9d4735c80868bc96424202e91f196be5de133461f6826571ad18e'
    assert digest(s.MODEL/'network.pt')=='de9dd222c6900ab12bae84bbb0983f98a619e52aafd63f559ab4981633a67d88'
    assert digest(s.CAL/'table.json')=='238d95a7f1db88e834bfd257a029940c48438ecaef54468e7eed0b1d19be6dcc'
    sources=[]
    for p,h in prev.SOURCES.items():
        assert digest(p/'report.json')==h and digest(p/'blind.json')==read(p/'report.json')['blind']
        sources.append(read(p/'blind.json')['rows'])
    items=[]
    for t,h,l in zip(*sources,strict=True):
        assert (t['q'],t['candidate'])==(h['q'],h['candidate'])==(l['q'],l['candidate'])
        boxes=[t['plain'],h['normal']['slot'],l['cut'][1] if l['cut'] else None]
        items.append(dict(q=t['q'],candidate=t['candidate'],first=boxes,same=[],shuffle=[]))
    assert len(items)==7714
    pin(OUT/'protocol.json',dict(source=OLD,scripts={k:digest(Path(k+'.py')) for k in
        ['iter54_repeat','iter53_cut','iter46_exact','iter51_box','iter45_screen','iter39_align']},
        scope='Fixed 7714 training pairs. First vote reused. At most two additional votes, predictions fixed.',
        policy='Only continue when both forecasts improve >.002, total cuts <=30%, one component. Shuffle cameras for extra steps only.',
        gate='Fixed and aligned proxy means each gain >=.010, lower95 positive vs original, first vote and shuffled.'))
    grid=np.load(s.NEW,mmap_mode='r',allow_pickle=False)
    if not (OUT/'blind.json').exists():select(items,grid)
    assess(grid,items)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(13)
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

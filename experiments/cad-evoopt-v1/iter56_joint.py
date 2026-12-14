"""Search for one through cut supported by both occupancy forecasts. Training pairs only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os,time,fcntl
import numpy as np
import torch
import iter54_repeat as prev
import iter56_box as rect
import iter56_disk as disk
from iter53_cut import s,prior,publish,digest,pin,read,aligned,summary,connected

OUT=prev.OUT.parent/'joint_holes'
OLD='83b0c4b1dfbb6504decd93f45d7a016ca9406900e3bf5dcafe182a12d88f7ef8'


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def apply(a,steps):
    for spec in steps:
        assert len(spec) in (4,6)
        a=(disk if len(spec)==4 else rect).edit(a,spec)
    return a


def search(args):
    a,p,q=args
    mass=a.sum()
    steps=[]
    first=[None,None]
    if connected(a>0):
        for n in range(3):
            limit=1.-.70*mass/a.sum()
            if limit<.01:break
            best=.002
            chosen=None
            for j,kind in enumerate((rect,disk)):
                spec,gain=kind.optimum(a,p,q,limit)
                if spec is None or gain<=.002:continue
                b=kind.edit(a,spec)
                if not connected(b>0):continue
                assert .01-1.e-7<=1.-b.sum()/a.sum()<=limit+1.e-7 and b.sum()>=mass*(.70-1.e-7)
                actual=min(prior.verify(b,h)-prior.verify(a,h) for h in (p,q))
                assert abs(actual-gain)<1.e-9
                if actual<=.002:continue
                if n==0:first[j]=list(spec)
                if actual>best:
                    best=actual
                    chosen=list(spec)
            if not chosen:break
            steps.append(chosen)
            a=apply(a,[chosen])
    return dict(initial=first,steps=steps)


def check():
    a=np.zeros((32,)*3)
    a[3:29,3:29,3:29]=1.
    for spec in [(2,15.5,16.5,4),(6,8,0,13,12,32)]:
        target=apply(a,[spec])
        steps=search((a,target,target))['steps']
        assert len(steps)==1 and np.array_equal(apply(a,steps),target)
        assert not search((a,a,target))['steps']
    b=rect.edit(a,(0,15,0,32,17,32))
    assert not connected(b>0) and not search((b,a,a))['steps']


@torch.inference_mode()
def select(items,grid):
    def model(folder):
        m=s.train.Network()
        m.load_state_dict(torch.load(folder/'network.pt',map_location='cpu',weights_only=True))
        return m.eval()
    m,n=model(s.LEARN),model(s.MODEL)
    table=np.array(read(s.CAL/'table.json')['values'])
    photos=torch.from_numpy(s.features())
    indices=[i for i,r in enumerate(items) if not r.get('extra')]
    assert len(indices)==5232
    new={}
    with ThreadPoolExecutor(5) as pool:
        for start in range(0,len(indices),12):
            if start%120==0:state('search',start)
            rows=[items[i] for i in indices[start:start+12]]
            a=grid[[r['candidate'] for r in rows]].astype(float)/255
            for label in ('same','shuffle'):
                x=s.train.lift(photos[[r['q'] for r in rows]],permuted=label=='shuffle')
                p=s.correct(m(x).sigmoid().numpy()*255,table).astype(float)/255
                q=n(x).sigmoid().numpy().astype(float)
                assert np.isfinite(p).all() and np.isfinite(q).all()
                for r,data in zip(rows,pool.map(search,zip(a,p,q)),strict=True):
                    new.setdefault(str(r['q']),{})[label]=data
    assert len(new)==len(indices)
    pin(OUT/'blind.json',dict(protocol=digest(OUT/'protocol.json'),actions=new))


def assess(grid,items):
    sealed=read(OUT/'blind.json')
    assert sealed['protocol']==digest(OUT/'protocol.json')
    fixed,scaled=[],[]
    data=sealed['actions']
    for start in range(0,len(items),24):
        if start%480==0:state('grid',start)
        arms=[]
        block=items[start:start+24]
        for r in block:
            a=grid[r['candidate']].astype(float)/255
            b=prev.apply(prev.first(a,r['first']),r['same'])
            key=str(r['q'])
            if r.get('extra'):
                assert key not in data
                arms.append([a,b,b,b,b,b])
                continue
            assert np.array_equal(a,b)
            same=data[key]['same']
            box,hole=[apply(b,[k]) if k else b for k in same['initial']]
            full,shuffle=[apply(b,data[key][k]['steps']) for k in ('same','shuffle')]
            assert min(full.sum(),shuffle.sum())>=(.70-1.e-7)*a.sum()
            arms.append([a,b,box,hole,full,shuffle])
        t=grid[[r['q'] for r in block]].astype(float)/255
        m=np.asarray(arms)
        fixed.extend(s.train.agreement(t,m))
        scaled.extend(np.column_stack([aligned(t,m[:,:3]),aligned(t,m[:,3:])]))
    state('statistics',len(items))
    metrics={}
    passed=True
    for label,vals in [('fixed',fixed),('aligned',scaled)]:
        before,pilot,box,hole,full,shuffle=np.asarray(vals).T
        old=read(prev.OUT/'report.json')['metrics'][label]['over_original']
        assert abs(pilot.mean()-old['new'])<1.e-8 and abs(before.mean()-old['old'])<1.e-8
        a,b,c=[summary(t,full) for t in [before,pilot,shuffle]]
        metrics[label]=dict(over_original=a,over_previous=b,over_shuffle=c,
            rect_vs_previous=summary(pilot,box),disk_vs_previous=summary(pilot,hole))
        passed &= a['delta']>=.010 and min(k['ci95'][0] for k in [a,b,c])>0
    counts={k:[sum(len(r[k]['steps'])==i for r in data.values()) for i in range(4)] for k in ('same','shuffle')}
    holes=sum(any(len(v)==4 for v in r['same']['steps']) for r in data.values())
    pin(OUT/'report.json',dict(status='completed',passed=bool(passed),n=len(items),metrics=metrics,
        active=len(data),disk_cases=holes,steps=counts,protocol=sealed['protocol'],blind=digest(OUT/'blind.json')))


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
    assert digest(prev.OUT/'blind.json')==read(prev.OUT/'report.json')['blind']
    assert all(digest(Path(k+'.py'))==v for k,v in read(prev.OUT/'protocol.json')['scripts'].items())
    items=read(prev.OUT/'blind.json')['rows']
    assert len(items)==7714
    pin(OUT/'protocol.json',dict(source=OLD,scripts={k:digest(Path(k+'.py')) for k in
        ['iter56_joint','iter56_box','iter56_disk','iter54_repeat','iter53_cut','iter46_screen','iter51_screen','iter45_screen','iter39_align']},
        scope='Fixed 7714 training pairs. Copy 2482 modified pairs exactly. Only search the other 5232.',
        policy='Maximize smaller soft-IoU gain over rectangular slots and round through cuts. Both gains >.002. Max three cuts, >=70% retained, six-connected. Shuffle new proposals only.',
        gate='Fixed and aligned proxy means each gain >=.010, lower95 positive vs original, prior and shuffled.'))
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

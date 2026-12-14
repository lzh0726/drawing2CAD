"""Training-only opportunity bound for Boolean combinations of three fixed neighbours."""
from pathlib import Path
import fcntl,os,time
import numpy as np
from iter45_screen import NFIT,PAIRS,AUX,connected,NEW,D,LEARN,agreement
from iter53_cut import pin,digest,read,publish,bound,summary,aligned
import iter54_repeat as prev

OUT=prev.OUT.parent/'peer_envelope'
SOURCE='83b0c4b1dfbb6504decd93f45d7a016ca9406900e3bf5dcafe182a12d88f7ef8'
NAMES=['first','second','third','drop','fill','median']


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,at=time.time(),pid=os.getpid(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def options(peers):
    a,b,c=peers
    drop=np.minimum(a,np.maximum(b,c))
    fill=np.maximum(a,np.minimum(b,c))
    mid=np.maximum(drop,np.minimum(b,c))
    return drop,fill,mid


def choices(peers):
    a=peers[0]
    m=a.sum()
    extra=[]
    for v in options(peers):
        # Count the material moved in both directions, not just the net change.
        if .01*m<=np.abs(a-v).sum()<=.30*m and connected(a>0) and connected(v>0):
            extra.append(v)
        else:extra.append(a)
    return np.stack([*peers,*extra])


def check():
    rng=np.random.default_rng(42)
    a,b,c=rng.random((3,32,32,32))
    x,y,m=options([a,b,c])
    assert np.all(x<=a) and np.all(y>=a) and np.array_equal(m,np.median([a,b,c],axis=0))
    a=np.ones((32,)*3)
    b=a.copy()
    b[12:16,:,:]=0.
    assert np.array_equal(choices([a,b,b])[3],a)
    b=a.copy()
    b[:4,2:10,:]=0.
    assert np.array_equal(choices([a,b,b])[3],b) and np.array_equal(choices([b,a,a])[4],a)
    assert np.array_equal(choices([a,b,a])[5],a)


def registered():
    assert digest(PAIRS/'neighbors.json')==read(PAIRS/'report.json')['neighbors']=='b212d363b62eff64d753202a5b0f9e64048bfced5e29afb154b003aa899695d1'
    assert digest(AUX/'signals.npz')==read(AUX/'report.json')['signals']
    assert digest(prev.OUT/'report.json')==SOURCE and digest(prev.OUT/'blind.json')==read(prev.OUT/'report.json')['blind']
    assert digest(NEW)==read(D/'report.json')['grid']['grid']
    table=np.array(read(PAIRS/'neighbors.json'))
    with np.load(AUX/'signals.npz',allow_pickle=False) as z:
        eligible=z['queries'][z['valid']]
    p=table[:NFIT]
    p=p[np.isin(p[:,0],eligible)]
    rows=read(prev.OUT/'blind.json')['rows']
    assert p.shape==(7714,4) and np.array_equal(p[:,:2],np.array([(r['q'],r['candidate']) for r in rows]))
    assert all(len(set(t))==4 for t in p) and not np.isin(p,table[NFIT:,0]).any()
    split=read(LEARN/'split.json')
    assert not np.isin(p[:,0],split['train']+split['check']).any()
    return p,rows


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    state('verify')
    check()
    pairs,rows=registered()
    pin(OUT/'protocol.json',dict(source=SOURCE,scripts={k:digest(Path(k+'.py')) for k in
        ['iter58_bound','iter45_screen','iter53_cut','iter39_align','iter54_repeat']},
        pairs=digest(PAIRS/'neighbors.json'),grid=digest(NEW),
        scope='Training only, 7714 existing quadruples. Min and max approximate intersection and union on partial grid cells. No deployed selector.',
        policy='A intersect (B union C), A union (B intersect C), median of A,B,C. 1-30 percent changed cells by mass, connected before and after.',
        gate='Oracle diagnostic only. Continue to blind selection if common upper vs first exceeds .010 and at least one proxy improves on the oracle among A,B,C by >=.003.'))
    grid=np.load(NEW,mmap_mode='r',allow_pickle=False)
    fixed,scaled=[],[]
    changed=np.zeros(3,int)
    for start in range(0,len(pairs),16):
        if start%480==0:state('bound',start)
        b=pairs[start:start+16]
        m=np.stack([choices(x) for x in grid[b[:,1:]].astype(float)/255])
        changed+=(m[:,3:]!=m[:,0:1]).any(axis=(2,3,4)).sum(0)
        prior=np.stack([prev.apply(prev.first(v[0],r['first']),r['same']) for r,v in zip(rows[start:start+len(b)],m)])
        truth=grid[b[:,0]].astype(float)/255
        assert min(truth.sum((1,2,3)))>0 and m.sum((2,3,4)).min()>0
        fixed.extend(agreement(truth,np.concatenate([m,prior[:,None]],axis=1)))
        scaled.extend(np.column_stack([aligned(truth,m[:,:3]),aligned(truth,m[:,3:]),
            aligned(truth,np.stack([prior,m[:,0],m[:,1]],axis=1))[:,0]]))
    state('analyze',len(pairs))
    x,y=map(np.asarray,[fixed,scaled])
    assert x.shape==y.shape==(7714,7)
    detail={}
    for label,scores in [('fixed',x),('aligned',y)]:
        assert np.isfinite(scores).all() and np.min(scores)>=0 and np.max(scores)<1.000001
        first=scores[:,0]
        pilot=scores[:,6]
        old=read(prev.OUT/'report.json')['metrics'][label]['over_original']
        assert abs(first.mean()-old['old'])<1.e-8 and abs(pilot.mean()-old['new'])<1.e-8
        best=scores[:,:3].max(1)
        extra=scores[:,3:6].max(1)
        detail[label]=dict(always={k:summary(first,scores[:,j]) for j,k in enumerate(NAMES[3:],3)},
            oracle_vs_first=summary(first,np.maximum(first,extra)),
            oracle_vs_three=summary(best,np.maximum(best,extra)),
            oracle_vs_previous=summary(pilot,np.maximum(pilot,extra)))
    def improvement(v,base):
        return np.column_stack([np.zeros(len(v)),v[:,3:6]-v[:,base:base+1]])
    limits={k:bound(improvement(x,j),improvement(y,j)) for j,k in ((0,'first'),(6,'previous'))}
    passed=limits['first']['common_upper']>.010 and max(m['oracle_vs_three']['delta'] for m in detail.values())>=.003
    pin(OUT/'report.json',dict(protocol=digest(OUT/'protocol.json'),status='completed',n=len(x),
        changes=dict(zip(NAMES[3:],changed.tolist())),metrics=detail,limits=limits,passed=bool(passed)))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(13)
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                state('completed',7714)
            except Exception:
                state('attention_required')
                raise

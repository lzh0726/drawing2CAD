"""Do alternative cut proposals have enough complementary signal on training pairs?"""
import os,time,fcntl
from pathlib import Path
import numpy as np
import iter51_screen as s
from iter51_screen import read,digest,pin,publish,prior,aligned,connected,summary

OUT=s.OUT.parent/'cut_complement'
SOURCES={prior.OUT:'0f4831c20eb1e3c94d13de7781a713f57a056506e7eb01305679e61f81a622f3',
         s.SOURCE:'d70f13232d7d586dd1169032c04a3edf1170a9fe984164ecb6cc0a2c71768ee0',
         s.OUT:'07fe74fa16ae3aacec6703b8a536d1cb0ecfe9777411603479cf33f981d4c34e'}
ARMS=('original','through','local','other','union','majority')


def status(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def bound(x,y):
    """Upper bound on min(mean gain fixed, mean gain aligned) with one action per pair."""
    assert x.shape==y.shape and np.all(x[:,0]==0) and np.all(y[:,0]==0)
    slope=x-y
    low,high=0.,1.
    best=(float('inf'),0.)
    for w in [0.,1.]:
        best=min(best,((y+w*slope).max(1).mean(),w))
    for _ in range(26):
        w=(low+high)*.5
        scores=y+w*slope
        i=np.arange(len(scores)),scores.argmax(1)
        best=min(best,(scores[i].mean(),w))
        if slope[i].mean()>0:high=w
        else:low=w
    allowed=(np.minimum(x,y)>1.e-6).any(1)
    return dict(fixed=float(x.max(1).mean()),aligned=float(y.max(1).mean()),
                common_upper=float(best[0]),weight=best[1],both_gain=int(allowed.sum()))


def choices(a,t,l,h):
    assert l is None or l[0] is False
    old=prior.edit(a,t)
    local=s.change(a,l)
    other=prior.edit(a,h)
    def protect(b):
        if np.array_equal(a,b):return a
        if not .01-1.e-7<=1.-b.sum()/a.sum()<=.30+1.e-7 or not connected(b>0):return a
        return b
    union=protect(np.minimum(old,local))
    keep=1*(old>0)+(local>0)+(other>0)>=2
    majority=protect(a*keep)
    return np.stack([a,old,local,other,union,majority])


def check():
    from itertools import product
    rng=np.random.default_rng(42)
    for _ in range(15):
        x,y=rng.uniform(-.5,.5,(2,4,3))
        x[:,0]=y[:,0]=0
        best=max(min(x[np.arange(4),j].mean(),y[np.arange(4),j].mean()) for j in product(range(3),repeat=4))
        b=bound(x,y)
        assert best<=b['common_upper']+1.e-12<=min(b['fixed'],b['aligned'])+1.e-11
    x=np.array([[0.,1.,0.]])
    assert abs(bound(x,x[:,[0,2,1]])['common_upper']-.5)<1.e-8
    a=np.zeros((32,)*3)
    a[2:22,2:22,2:22]=1.
    t=[2,2,2,6,6,22]
    u=[12,2,2,16,6,22]
    v=choices(a,t,[False,u],u)
    assert np.array_equal(v[5],v[2]) and v[4].sum()==a.sum()-640
    assert np.array_equal(choices(a,t,[False,[2,2,2,9,22,22]],None)[4],a)
    assert np.array_equal(choices(a,None,[False,[7,2,2,10,22,22]],None)[4],a)


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    status('verify')
    check()
    inputs=[]
    for p,h in SOURCES.items():
        r=read(p/'report.json')
        assert digest(p/'report.json')==h and r['blind']==digest(p/'blind.json')
        assert r['protocol']==digest(p/'protocol.json')==read(p/'blind.json')['protocol']
        inputs.append(read(p/'blind.json')['rows'])
    pairs=np.array([[r['q'],r['candidate']] for r in inputs[0]])
    assert len(pairs)==7714 and len(set(pairs[:,0]))==7714
    assert all(pairs.tolist()==[[r['q'],r['candidate']] for r in rows] for rows in inputs[1:])
    assert digest(s.NEW)==read(s.D/'report.json')['grid']['grid']
    pin(OUT/'protocol.json',dict(sources={p.name:h for p,h in SOURCES.items()},
        scripts={f:digest(Path(f)) for f in ['iter53_cut.py','iter51_screen.py','iter39_align.py','iter45_screen.py']},
        scope='7714 existing training queries with the same first neighbor. Scores are grid proxies only.',
        primary='Union of through and local cuts. Enforce 1-30 percent removal and one 6-connected component.',
        gate='Both proxy gains >=.010 and lower95 positive. Fixed must also beat the first through-cut with lower95 positive.',
        alternative='Voxel majority among three cuts. Truth-based common bounds are diagnostics only.'))
    grid=np.load(s.NEW,mmap_mode='r',allow_pickle=False)
    fixed,scaled=[],[]
    for start in range(0,len(pairs),20):
        if start%600==0:status('compare',start)
        b=pairs[start:start+20]
        a=grid[b[:,1]].astype('float64')/255
        c=np.stack([choices(v,inputs[0][j]['plain'],inputs[2][j]['cut'],inputs[1][j]['normal']['slot'])
                    for j,v in enumerate(a,start)])
        assert (c<=a[:,None]).all()
        truth=grid[b[:,0]].astype('float64')/255
        fixed.extend(s.train.agreement(truth,c))
        scaled.extend(np.hstack([aligned(truth,c[:,:3]),aligned(truth,c[:,3:])]))
    x,y=map(np.asarray,[fixed,scaled])
    assert x.shape==y.shape==(7714,6) and all(np.all((v>=0)&(v<=1.000001)) for v in (x,y))
    for k,folder,label in [(1,prior.OUT,'plain'),(2,s.OUT,'cut'),(3,s.SOURCE,'slot')]:
        assert abs(x[:,k].mean()-read(folder/'report.json')['metrics'][label]['new'])<1.e-8
    assert abs(y[:,0].mean()-read(s.OUT/'report.json')['metrics']['aligned']['old'])<1.e-8
    status('complement',len(x))
    oracle={name:bound(x[:,:n]-x[:,0:1],y[:,:n]-y[:,0:1])
            for name,n in [('two',3),('three',4),('combined',6)]}
    metrics={key:{k:summary(v[:,0],v[:,j]) for j,k in enumerate(ARMS) if j}
             for key,v in [('fixed',x),('aligned',y)]}
    extra=summary(x[:,1],x[:,4])
    passed=all(t['union']['delta']>=.010 and t['union']['ci95'][0]>0 for t in metrics.values()) and extra['ci95'][0]>0
    pin(OUT/'report.json',dict(status='completed',n=len(x),protocol=digest(OUT/'protocol.json'),passed=bool(passed),
        oracle=oracle,metrics=metrics,union_vs_through=extra,
        local_count=sum(r['cut'] is not None for r in inputs[2])))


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
                status('completed',7714)
            except Exception:
                status('attention_required')
                raise

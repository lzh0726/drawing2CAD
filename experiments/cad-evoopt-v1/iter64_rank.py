"""Candidate-pair differences projected into ordered images. Training bank only."""
from pathlib import Path
import fcntl,os,time
import numpy as np
from iter64_pair import features,check,MODES,PAIRS
from iter48_rank import OUT as HIST,F,NEW,train,publish,read,digest,pin

OUT=HIST.parent/'pair_local'
SOURCE='a5ae9c071b9c0a19734b3993c629f60f5dd67caaf4082c696a4dfb4af7e5d6bc'
EDGES=np.array([[1,-1,0],[1,0,-1],[0,1,-1]],float)
RIDGE=.02


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,at=time.time(),pid=os.getpid(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def fit(x,y):
    # No intercept. Reversing a comparison reverses its predicted advantage.
    scale=np.sqrt(np.mean(x*x,axis=(0,1))).clip(1.e-8)
    u=(x/scale).reshape(-1,len(scale))
    b=y.ravel()
    w=np.linalg.solve(u.T@u+len(u)*RIDGE*np.eye(len(scale)),u.T@b)
    return w/scale


def verify():
    check()
    np.testing.assert_array_equal(EDGES,np.stack([np.eye(3)[i]-np.eye(3)[j] for i,j in PAIRS]))
    x=np.random.default_rng(42).normal(size=(128,3))
    d=x@EDGES.T
    np.testing.assert_allclose(d@EDGES/3,x-x.mean(axis=1,keepdims=True),atol=1.e-12)
    w=fit(d[:,:,None],d)
    np.testing.assert_allclose(w,[1/(1+RIDGE)])
    assert np.all(fit(np.zeros((128,3,12)),d)==0)
    assert digest(HIST/'report.json')==SOURCE
    assert digest(F/'sealed.json')==read(F/'report.json')['ranking']['seal']
    assert digest(NEW)=='5b9ef7f300be3c3034600f6abfd85e72212a0a73c0f656b70246cea8fc23f89a'
    pin(OUT/'protocol.json',dict(previous=SOURCE,images='Eight ordered views. Candidate grids only, with no access to held target shape.',
        scripts={s:digest(Path(s+'.py')) for s in ['iter64_pair','iter64_rank','iter32_fit','iter14_rank','iter27_planes']},
        ridge=RIDGE,plan='Learn residual of pairwise kernel score differences on reliable train triples. Zero intercept. Sum incident edge corrections / 3. Keep original when any candidate grid missing.',
        gate='Primary real mask. Both 2000 and stable 1982 require >=.005 over frozen kernel, lower95 positive versus kernel and both controls. Diagnostic only.',
        negative=['roll XYZ by 8 cells before projection','project a uniform grid']))


def choose():
    _,images,pairs,_,_,geom,good,y=train.inputs()
    n=train.NFIT
    grid=np.load(NEW,mmap_mode='r',allow_pickle=False)
    present=grid.reshape(len(grid),-1).any(1)
    assert not present[pairs[n:,0]].any() and len(pairs)==n+2000 and good.sum()==7985
    valid=present[pairs[:,1:]].all(1)
    use=good&valid[:n]
    assert use.sum()>7500
    state('baseline')
    base=train.baseline(images,pairs,geom)
    prior=read(F/'sealed.json')
    chosen=dict(kernel=base[n:].argmax(1).tolist())
    assert chosen['kernel']==prior['choices']['kernel'] and pairs[n:,0].tolist()==prior['queries']
    idx=np.flatnonzero(valid)
    values=np.zeros((3,len(pairs),3,12))
    for k in range(0,len(idx),8):
        j=idx[k:k+8]
        values[:,j]=features(images[pairs[j]],grid[pairs[j,1:]])
        if k%320==0:state('project',k)
    weights={}
    residual=(y[use]-base[:n][use])@EDGES.T
    for name,x in zip(MODES,values,strict=True):
        w=fit(x[:n][use],residual)
        pred=base[n:]+(x[n:]@w)@EDGES/3.
        assert np.isfinite(pred).all()
        np.testing.assert_allclose(pred.sum(1),base[n:].sum(1),atol=1.e-10)
        np.testing.assert_array_equal(pred[~valid[n:]],base[n:][~valid[n:]])
        chosen[name]=pred.argmax(1).tolist()
        weights[name]=w.tolist()
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),choices=chosen,weights=weights,fit=int(use.sum()),
        covered=int(valid[n:].sum()),queries=pairs[n:,0].tolist()))


def assess():
    s=read(OUT/'sealed.json')
    assert s['protocol']==digest(OUT/'protocol.json')
    assert digest(train.PAIRS/'labels.json')==read(train.PAIRS/'report.json')['labels']
    rows=read(train.PAIRS/'labels.json')[train.NFIT:]
    assert s['queries']==[r['i'] for r in rows] and len(rows)==2000
    score=np.asarray([r['scores'] for r in rows])
    stable=score[:,:,1].max(1)<=.005*read(train.PAIRS/'protocol.json')['pose_grid']**2
    assert stable.sum()==1982
    choices=s['choices']
    val={k:score[np.arange(len(rows)),v,0] for k,v in choices.items()}
    assert abs(val['kernel'].mean()-.66580)<1.e-5
    metrics={}
    for name,mask in [('all',np.ones(2000,bool)),('stable',stable)]:
        contrast={k:train.summary(val[k][mask],val['real'][mask]) for k in ('kernel','shifted','uniform')}
        metrics[name]=dict(delta=contrast,passed=bool(contrast['kernel']['delta']>=.005
                            and min(v['ci95'][0] for v in contrast.values())>0))
    pin(OUT/'report.json',dict(status='completed',n=len(rows),protocol=s['protocol'],seal=digest(OUT/'sealed.json'),
        metrics=metrics,fit=s['fit'],coverage=s['covered'],passed=all(v['passed'] for v in metrics.values()),
        changes={k:int(np.sum(np.asarray(v)!=choices['kernel'])) for k,v in choices.items()}))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    os.umask(0o077)
    os.nice(14)
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('verify')
                verify()
                if not (OUT/'sealed.json').exists():choose()
                state('compare')
                assess()
                state('completed',2000)
            except Exception:
                state('attention_required')
                raise

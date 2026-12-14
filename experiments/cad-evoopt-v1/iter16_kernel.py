"""Change only the image-based estimate of normalized volume, never the candidate selector."""
import os, fcntl, time, hashlib
from pathlib import Path
import numpy as np
from bench_manifest import read, digest, publish
from iter2_joint import pin
import iter14_rank as old
from iter14_rank import I, PAIRS, NFIT, rank, volume, summary

OUT=I/'kernel_volume'


def state(phase,**more):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**more))


def design(images,params):
    x=volume._features(images)
    x=np.clip((x-params['mu'])/params['std'],-4,4)
    x=(x/np.sqrt(x.shape[1])).astype('f')
    # Preserve camera order. Fit means and standard deviations come only from the auxiliary library.
    y=images.reshape(len(images),3,8,16,2,16,2).mean((4,6),dtype=np.float32).reshape(len(images),3,-1)
    return [x]+[np.ascontiguousarray(y[:,k]) for k in range(3)]


def kernel(query,bank):
    def terms(x,y):
        return x@y.T,np.square(x).sum(1)[:,None]+np.square(y).sum(1)
    prod,n=terms(query[0],bank[0])
    result=.2*prod+.4*np.exp(-np.sqrt(np.maximum(n-2*prod,0)))
    score=0.
    for x,y,w in zip(query[1:],bank[1:],(.55,.30,.15)):
        dot,n=terms(x,y)
        score+=w*dot/np.maximum(n-dot,1.e-6)
    return result+.6*np.clip(score,0,1)**4


def forecast(x,bank,model):
    chunks=[]
    for i in range(0,len(x[0]),256):
        q=[a[i:i+256] for a in x]
        chunks.append(kernel(q,bank)@model['alpha']+model['avg'])
    return np.concatenate(chunks)


def block(x,ids):
    return [np.ascontiguousarray(a[ids]) for a in x]


def solve(x,idx,g):
    labels=volume.log_volume(g[idx])
    assert np.isfinite(labels).all()
    bank=block(x,idx)
    size=len(idx)
    K=np.empty((size,size))
    for i in range(0,size,256):
        j=min(i+256,size)
        sub=kernel(block(bank,slice(i,j)),block(bank,slice(0,j)))
        K[i:j,:i]=sub[:,:i]
        K[:i,i:j]=sub[:,:i].T
        K[i:j,i:j]=(sub[:,i:]+sub[:,i:].T)*.5
        if not i%1024:state('kernel',n=j)
    np.fill_diagonal(K,1+.2*np.square(bank[0]).sum(1)+.08)
    center=labels.mean()
    state('solve')
    alpha=np.linalg.solve(K,labels-center)
    assert np.isfinite(alpha).all() and np.max(np.abs(K@alpha+center-labels))<1.e-6
    return dict(ids=idx,avg=center,alpha=alpha)


def source():
    params=read(old.OUT/'protocol.json')
    lock=read(old.OUT/'sealed.json')
    r=read(old.OUT/'report.json')
    assert r['passed'] and r['seal']==digest(old.OUT/'sealed.json')
    assert r['protocol']==lock['protocol']==digest(old.OUT/'protocol.json')
    assert params['source']==digest(PAIRS/'report.json') and params['reference']==digest(rank.OUT/'report.json')
    assert all(digest(Path(f))==v for f,v in params['scripts'].items())
    def model(k):
        p=old.OUT/(k+'.npz')
        assert lock['weights'][k]==digest(p)
        with np.load(p,allow_pickle=False) as d:return dict(d)
    return lock,model('estimator'),model('both')


def error_screen(images,pairs,masked,ids,good,params):
    idx=ids[np.isfinite(masked[ids]).all(1)]
    assert len(idx)==params['n_fit']==9738 and not np.isin(pairs[:,0],idx).any()
    assert np.isnan(masked[pairs[:,0]]).all()
    x=design(images,params)
    model=solve(x,idx,masked)
    f=OUT/'kernel.npz'
    if not f.exists():
        with f.with_suffix('.tmp').open('wb') as w:np.savez(w,**model)
        f.with_suffix('.tmp').replace(f)
    with np.load(f,allow_pickle=False) as w:
        assert all(np.allclose(w[k],v,atol=1.e-9,rtol=1.e-8) for k,v in model.items())
    state('predict')
    q=pairs[:,0]
    baseline=volume.predict(images[q],params)
    z=forecast(block(x,q),block(x,idx),model)
    assert np.isfinite(z).all()
    pin(OUT/'predictions.json',dict(queries=q.tolist(),old=baseline.tolist(),new=z.tolist(),
        kernel=digest(f),protocol=digest(OUT/'protocol.json')))
    # Only the 7,985 historical fitting queries are checked here. Held-out labels are not used.
    items,train,held=old.population()
    aux=read(old.BANK/'gallery.json')
    assert set(aux)=={items[j]['id'] for j in train} and not set(held).intersection(train)
    rows=q[:NFIT][good]
    y=volume.log_volume(np.array([aux[items[j]['id']] for j in rows]))
    assert np.isfinite(y).all() and len(y)==7985
    a,b=[abs(y-v[:NFIT][good]) for v in (baseline,z)]
    stats=summary(-a,-b)
    gain=1-b.mean()/a.mean()
    return dict(n=len(y),fit=len(idx),mae_before=float(a.mean()),mae_after=float(b.mean()),
        relative_reduction=float(gain),improvement_ci95=stats['ci95'],passed=bool(gain>=.08 and stats['ci95'][0]>0))


def apply_candidate(x,g,cues,queries,model):
    c=cues.copy()
    c[:,:,-1]=volume.compare(np.repeat(queries,3),g.reshape(-1,7)).reshape(-1,3)
    p=rank.base.predict(old.augment(x,c,'both'),model)
    assert np.isfinite(p).all()
    return p


def held(images,pairs,g,lock,model):
    state('held_replay')
    pred=read(OUT/'predictions.json')
    assert pred['queries']==pairs[:,0].tolist() and pred['kernel']==digest(OUT/'kernel.npz')
    p=pairs[NFIT:]
    unique,b=np.unique(p,return_inverse=True)
    b=b.reshape(-1,4)
    views=images[unique]
    g=g[NFIT:]
    original,updated=[np.asarray(pred[k][NFIT:]) for k in ('old','new')]
    z=np.zeros(len(views))
    z[b[:,0]]=original
    v,a=rank.extract(views,b)
    x=rank.design(v,g,a,'matched')
    cues=old.extra_features(views,b,g,z)
    replay=apply_candidate(x,g,cues,original,model).argmax(1)
    assert replay.tolist()==lock['picks']['both']
    choices=apply_candidate(x,g,cues,updated,model).argmax(1)
    pin(OUT/'sealed.json',dict(old=replay.tolist(),new=choices.tolist(),queries=pred['queries'][NFIT:],
        predictions=digest(OUT/'predictions.json')))
    rows=read(PAIRS/'labels.json')[NFIT:]
    assert [r['i'] for r in rows]==pred['queries'][NFIT:]
    values=np.array([r['scores'] for r in rows])
    clean=values[:,:,1].max(1)<=.005*read(PAIRS/'protocol.json')['pose_grid']**2
    a,b,c=[values[np.arange(len(values)),t,0] for t in (replay,choices,lock['picks']['matched'])]
    assert abs(a.mean()-read(old.OUT/'report.json')['all']['both']['new'])<1.e-9
    def check(m):
        x=summary(a[m],b[m])
        y=summary(c[m],b[m])
        return dict(previous=x,geometry=y,passed=x['ci95'][0]>0 and y['delta']>=.005)
    return dict(all=check(np.ones(len(a),bool)),clean=check(clean),seal=digest(OUT/'sealed.json'))


def run():
    lock,params,model=source()
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),parent=digest(old.OUT/'report.json'),
        features='normalized moment linear .2 + Laplacian .4 + 16px ordered Tanimoto^4 .6, ridge .08',
        gate='MAE decreases 8 percent with positive lower CI; then held > both lower95 positive and >=matched+.005, all and clean',
        seed=42,scope='public train only, fixed matched ranker, no test or validation'))
    _,images,pairs,masked,ids,g,good,_=old.inputs()
    audit=error_screen(images,pairs,masked,ids,good,params)
    pin(OUT/'screen.json',audit)
    result={}
    if audit['passed']:result=held(images,pairs,g,lock,model)
    advance=audit['passed'] and result['all']['passed'] and result['clean']['passed']
    pin(OUT/'report.json',dict(errors=audit,ranking=result,passed=advance,protocol=digest(OUT/'protocol.json'),
         predictions=digest(OUT/'predictions.json'),screen=digest(OUT/'screen.json')))


if __name__=='__main__':
    os.umask(0o077)
    os.nice(14)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('prepare')
                run()
                state('completed')
            except Exception:
                state('attention_required')
                raise

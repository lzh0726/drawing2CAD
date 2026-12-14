"""Material distributions from images only for the query, supervised on independent solids."""
from pathlib import Path
import os, fcntl, time
import numpy as np
from bench_manifest import digest, read, publish
from iter2_joint import pin
import iter16_kernel as ref
from iter17_screen import affinity, OUT as SCREEN, summary, I, rank, NFIT, PAIRS
from iter14_rank import inputs,extra_features

OUT=I/'mass_profile_train'


def state(phase,**more):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**more))


def estimate(images,ids,params,profiles):
    # Identical image kernel to round 16, with 48 response columns. No queried labels in this block.
    x=ref.design(images,params)
    bank=ref.block(x,ids)
    n=len(ids)
    K=np.empty((n,n))
    for start in range(0,n,256):
        end=min(n,start+256)
        block=ref.kernel(ref.block(bank,slice(start,end)),ref.block(bank,slice(0,end)))
        K[start:end,:start]=block[:,:start]
        K[:start,start:end]=block[:,:start].T
        K[start:end,start:end]=(block[:,start:]+block[:,start:].T)*.5
        if not start%1024:state('kernel',n=end)
    np.fill_diagonal(K,1+.2*np.square(bank[0]).sum(1)+.08)
    target=profiles[ids].reshape(n,48)
    avg=target.mean(0)
    state('solve')
    alpha=np.linalg.solve(K,target-avg)
    assert np.max(np.abs(K@alpha+avg-target))<1.e-6
    return x,dict(ids=ids,alpha=alpha,avg=avg)


def normalize(a):
    y=np.maximum(a.reshape(-1,3,16),0.)
    assert np.isfinite(y).all() and y.sum(2).min()>0
    return y/y.sum(2,keepdims=True)


def signals(predicted,known,u,v):
    # Histogram intersections and displacement of cumulative mass along each axis.
    a=predicted[:,None]
    bound=affinity(a,known,u[:,None],v)
    dist=np.abs((a-known).cumsum(-1)).mean(-1)
    tv=.5*np.abs(a-known).sum(-1)
    return np.concatenate([bound,dist,tv,bound.min(2,keepdims=True),dist.max(2,keepdims=True),tv.max(2,keepdims=True)],2)

def save(name,model):
    p=OUT/(name+'.npz')
    if not p.exists():
        with p.with_suffix('.tmp').open('wb') as f:np.savez(f,**model)
        p.with_suffix('.tmp').replace(p)
    with np.load(p,allow_pickle=False) as m:
        assert all(np.allclose(v,m[k],atol=1.e-9,rtol=1.e-8) for k,v in model.items())
    return digest(p)


def prepare():
    screen=read(SCREEN/'report.json')
    assert screen['passed'] and screen['gallery']==digest(SCREEN/'gallery.npy')
    assert screen['protocol']==digest(SCREEN/'protocol.json')
    assert read(SCREEN/'protocol.json')['pairs']==digest(PAIRS/'report.json')
    r=read(ref.OUT/'report.json')
    assert r['passed'] and r['ranking']['seal']==digest(ref.OUT/'sealed.json')
    assert r['predictions']==digest(ref.OUT/'predictions.json')
    sealed=read(ref.OUT/'sealed.json')
    assert sealed['predictions']==r['predictions']
    _,params,previous=ref.source()
    _,images,pairs,masked,ids,g,good,y=inputs()
    q=pairs[:,0]
    pred=read(ref.OUT/'predictions.json')
    assert pred['queries']==q.tolist() and pred['kernel']==digest(ref.OUT/'kernel.npz')
    ids=ids[np.isfinite(masked[ids]).all(1)]
    with np.load(ref.OUT/'kernel.npz',allow_pickle=False) as m:
        assert np.array_equal(m['ids'],ids)
    profiles=np.load(SCREEN/'gallery.npy',allow_pickle=False)
    assert np.isnan(profiles[q[NFIT:]]).all() and not np.isin(ids,q).any()
    idx=ids[np.isfinite(profiles[ids]).all((1,2))]
    assert len(idx)>=.99*len(ids)
    state('image_estimator',n=len(idx))
    design,model=estimate(images,idx,params,profiles)
    weights={'estimator':save('estimator',model)}
    state('predict')
    mass=normalize(ref.forecast(ref.block(design,q),ref.block(design,idx),model))
    del design
    refmass=profiles[pairs[:,1:]]
    missing=~np.isfinite(refmass).all((2,3))
    refmass[missing]=model['avg'].reshape(3,16)
    z=np.zeros(len(images))
    z[q]=np.asarray(pred['new'])
    w=np.exp(ref.volume.log_volume(g.reshape(-1,7))).reshape(-1,3)
    extra=signals(mass,refmass,np.exp(z[q]),w)
    assert extra.shape==(len(q),3,12) and np.isfinite(extra).all()
    state('features')
    vis,agree=rank.extract(images,pairs)
    raw=rank.design(vis,g,agree,'matched')
    state('backproject')
    x=ref.old.augment(raw,extra_features(images,pairs,g,z),'both')
    replay=rank.base.predict(x[NFIT:],previous).argmax(1)
    assert replay.tolist()==sealed['new'] and sealed['queries']==q[NFIT:].tolist()
    picks={'kernel':replay.tolist()}
    for name,mode in [('zero','zero'),('shuffled','shuffled'),('profile','both')]:
        state('fit_'+name)
        a=ref.old.augment(x,extra,mode)
        fitted=rank.base.fit(a[:NFIT][good],y[good])
        scores=rank.base.predict(a[NFIT:],fitted)
        assert scores.shape==(2000,3) and np.isfinite(scores).all()
        picks[name]=scores.argmax(1).tolist()
        weights[name]=save(name,fitted)
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),weights=weights,
        queries=q[NFIT:].tolist(),picks=picks,used=len(idx),missing=int(missing.sum())))


def assess():
    plan=read(OUT/'protocol.json')
    seal=read(OUT/'sealed.json')
    assert seal['protocol']==digest(OUT/'protocol.json')
    assert all(digest(Path(k))==v for k,v in plan['scripts'].items())
    assert all(digest(OUT/(k+'.npz'))==v for k,v in seal['weights'].items())
    assert digest(PAIRS/'report.json')==plan['pairs'] and read(PAIRS/'report.json')['labels']==digest(PAIRS/'labels.json')
    rows=read(PAIRS/'labels.json')[NFIT:]
    assert [r['i'] for r in rows]==seal['queries']
    values=np.array([r['scores'] for r in rows])
    clean=values[:,:,1].max(1)<=.005*read(PAIRS/'protocol.json')['pose_grid']**2
    scores={k:values[np.arange(len(rows)),idx,0] for k,idx in seal['picks'].items()}
    assert abs(scores['kernel'].mean()-read(ref.OUT/'report.json')['ranking']['all']['previous']['new'])<1.e-9
    def compare(mask):
        changes={k:summary(scores['kernel'][mask],v[mask]) for k,v in scores.items() if k!='kernel'}
        s=changes['profile']
        passed=s['delta']>=.005 and s['ci95'][0]>0 and s['new']>max(changes[k]['new'] for k in ('shuffled','zero'))
        return dict(changes,n=int(mask.sum()),passed=bool(passed))
    a=compare(np.ones(len(rows),bool))
    b=compare(clean)
    pin(OUT/'report.json',dict(passed=a['passed'] and b['passed'],all=a,clean=b,used=seal['used'],
        missing=seal['missing'],metric='train mesh proxy, not OCCT',protocol=seal['protocol'],seal=digest(OUT/'sealed.json')))


def run():
    files=['iter17_rank.py','iter17_screen.py','iter17_profiles.py','iter16_kernel.py','iter14_rank.py','iter5_rank.py']
    pin(OUT/'protocol.json',dict(scripts={k:digest(Path(k)) for k in files},screen=digest(SCREEN/'report.json'),
        previous=digest(ref.OUT/'report.json'),pairs=digest(PAIRS/'report.json'),seed=42,
        scope='training library only, image-only query, fixed triples',
        gate='all and clean: delta over kernel >=.005, lower95>0, and above shuffled and zero; Dev-Mine200 requires +.010 over matched, lower95>0, validity nondecreasing, zero timeouts'))
    if not (OUT/'sealed.json').exists():prepare()
    state('assess')
    assess()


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

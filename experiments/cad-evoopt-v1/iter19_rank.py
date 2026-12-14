"""Compare ranking objectives on exactly the same image-only queries and fixed library triples."""
from pathlib import Path
import os,time,fcntl
import numpy as np
from bench_manifest import read,digest,publish
from iter2_joint import pin
from iter14_rank import I,PAIRS,NFIT,inputs,rank,extra_features,augment,summary
import iter16_kernel as v16
from iter19_loss import fit,REG

OUT=I/'weighted_rank'
FILES=['iter19_loss','iter19_rank','iter16_kernel','iter14_rank','iter14_volume','iter14_hull','iter8_rank','iter5_rank']


def state(phase):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def features():
    report=read(v16.OUT/'report.json')
    assert report['passed'] and report['ranking']['seal']==digest(v16.OUT/'sealed.json')
    assert report['predictions']==digest(v16.OUT/'predictions.json')==read(v16.OUT/'sealed.json')['predictions']
    assert read(v16.OUT/'protocol.json')['script']==digest(Path('iter16_kernel.py'))
    _,_,previous=v16.source()
    _,images,pairs,_,_,g,good,y=inputs()
    z=np.zeros(len(images))
    p=read(v16.OUT/'predictions.json')
    assert p['queries']==pairs[:,0].tolist() and p['kernel']==digest(v16.OUT/'kernel.npz')
    z[pairs[:,0]]=p['new']
    state('image_features')
    vis,agree=rank.extract(images,pairs)
    x=rank.design(vis,g,agree,'matched')
    state('shell_features')
    x=augment(x,extra_features(images,pairs,g,z),'both')
    selected=rank.base.predict(x[NFIT:],previous).argmax(1)
    assert selected.tolist()==read(v16.OUT/'sealed.json')['new']
    return x[:NFIT][good],y[good],x[NFIT:],pairs[NFIT:,0].tolist(),selected.tolist()


def save(key,model):
    path=OUT/(key+'.npz')
    if not path.exists():
        with path.with_suffix('.tmp').open('wb') as f:np.savez(f,**model)
        path.with_suffix('.tmp').replace(path)
    with np.load(path,allow_pickle=False) as a:
        assert all(np.allclose(a[k],v,atol=1.e-9,rtol=1.e-8) for k,v in model.items())
    return digest(path)


def train():
    pin(OUT/'protocol.json',dict(scripts={k:digest(Path(k+'.py')) for k in FILES},
        pairs=digest(PAIRS/'report.json'),previous=digest(v16.OUT/'report.json'),seed=42,
        n_fit=7985,n_held=2000,mask='same as round 16',regularizer=REG,
        primary='IoU-gap pairwise vs previous locked v16 and refitted squared. Uniform is an ablation, permuted labels are a negative control.',
        gate='weighted >= both baselines+.005, lower95 positive vs both, above permuted; all and stable',
        transfer='Dev-Mine200 >= kernel+.010 with positive lower95, no validity loss or timeouts; mixed Dev60 >= original+.01, positive lower95 without loss in raw or scale.'))
    x,y,h,queries,previous=features()
    assert len(x)==7985 and h.shape[0]==2000 and np.isfinite(y).all()
    state('refit')
    m=rank.base.fit(x,y)
    z=rank.base.basis(x,m)
    choices=dict(kernel=previous,squared=rank.base.predict(h,m).argmax(1).tolist())
    weights={'squared':save('squared',m)}
    details={}
    # Ordinary permutation on each row. Do not force a swap, which would make the control anti-correlated.
    perm=np.random.default_rng(42).permuted(y,axis=1)
    assert np.array_equal(np.sort(y,axis=1),np.sort(perm,axis=1))
    for key in ('permuted','uniform','weighted'):
        state(key)
        coef,info=fit(z,perm if key=='permuted' else y,uniform=key=='uniform')
        assert info['converged'] and info['n_pairs']==3*len(x)
        select=dict(m,coef=coef)
        score=rank.base.predict(h,select)
        assert np.isfinite(score).all() and score.shape==(2000,3)
        choices[key]=score.argmax(1).tolist()
        weights[key]=save(key,select)
        details[key]=info
    pin(OUT/'sealed.json',dict(queries=queries,choices=choices,weights=weights,fit=details,protocol=digest(OUT/'protocol.json')))


def assess():
    lock=read(OUT/'sealed.json')
    cfg=read(OUT/'protocol.json')
    assert lock['protocol']==digest(OUT/'protocol.json') and cfg['pairs']==digest(PAIRS/'report.json')
    assert all(digest(Path(k+'.py'))==v for k,v in cfg['scripts'].items())
    assert all(digest(OUT/(k+'.npz'))==v for k,v in lock['weights'].items())
    assert read(PAIRS/'report.json')['labels']==digest(PAIRS/'labels.json')
    rows=read(PAIRS/'labels.json')[NFIT:]
    assert [r['i'] for r in rows]==lock['queries']
    y=np.array([r['scores'] for r in rows])
    stable=y[:,:,1].max(1)<=.005*read(PAIRS/'protocol.json')['pose_grid']**2
    assert stable.sum()==1982
    values={k:y[np.arange(len(rows)),idx,0] for k,idx in lock['choices'].items()}
    def check(mask,name):
        v=values['weighted'][mask]
        delta={k:summary(a[mask],v) for k,a in values.items() if k!='weighted'}
        assert abs(delta['kernel']['old']-read(v16.OUT/'report.json')['ranking'][name]['previous']['new'])<1.e-10
        passes=all(delta[k]['delta']>=.005 and delta[k]['ci95'][0]>0 for k in ('kernel','squared'))
        return dict(comparisons=delta,passed=bool(passes and delta['permuted']['delta']>0),n=len(v))
    a,b=check(np.ones(len(rows),bool),'all'),check(stable,'clean')
    pin(OUT/'report.json',dict(metric='96 square ray proxy on training library only',all=a,clean=b,
        fit=lock['fit'],passed=a['passed'] and b['passed'],seal=digest(OUT/'sealed.json'),protocol=lock['protocol']))


if __name__=='__main__':
    os.umask(0o077)
    os.nice(14)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                if not (OUT/'sealed.json').exists():train()
                state('assess')
                assess()
                state('completed')
            except Exception:
                state('attention_required')
                raise

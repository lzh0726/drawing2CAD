"""Test incremental utility of true volume marginals on fitting triples only."""
from pathlib import Path
import os, fcntl, time, numpy as np
from bench_manifest import digest, read, publish
from iter2_joint import pin
from iter5_voxel import meshes, population
from iter14_rank import BANK, PAIRS, NFIT, I, summary, rank, volume
from iter17_profiles import profile

OUT=I/'mass_profile_screen'


def state(phase,**more):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**more))


def evidence():
    items,train,held=population()
    cfg=read(rank.OUT/'protocol.json')
    assert cfg['data']==digest(PAIRS/'report.json') and cfg['bank']==digest(BANK/'report.json')
    assert read(BANK/'report.json')['gallery']==digest(BANK/'gallery.json')
    src=read(PAIRS/'report.json')
    assert all(digest(PAIRS/(k+'.json'))==src[k] for k in ('protocol','neighbors','labels'))
    triples=np.asarray(read(PAIRS/'neighbors.json'))[:NFIT]
    assert set(triples.flat)<=set(train) and not np.isin(triples,held).any()
    g=read(BANK/'gallery.json')
    attr=np.full((len(items),7),np.nan)
    for j in train:
        v=g[items[j]['id']]
        if v is not None:attr[j]=v
    assert np.isnan(attr[held]).all()
    labels=read(PAIRS/'labels.json')[:NFIT]
    assert [r['i'] for r in labels]==triples[:,0].tolist()
    y=np.asarray([r['scores'] for r in labels])
    use=(y[:,:,1].max(1)<=.005*read(PAIRS/'protocol.json')['pose_grid']**2)&np.isfinite(attr[triples]).all((1,2))
    assert use.sum()==read(rank.OUT/'report.json')['fit']==7985
    return items,train,attr,triples[use],y[use,:,0]


def extract(items,train):
    f=OUT/'gallery.npy'
    if not f.exists():
        x=np.full((len(items),3,16),np.nan)
        for n,(i,raw) in enumerate(meshes(items,train),1):
            h=profile(raw)
            if h is not None:
                assert np.isfinite(h).all() and np.allclose(h.sum(1),1.) and h.min()>=0
                x[i]=h
            if not n%500:state('profiles',n=n)
        assert n==len(train)
        with f.with_suffix('.tmp').open('wb') as handle:np.save(handle,x)
        f.with_suffix('.tmp').replace(f)
    x=np.load(f,allow_pickle=False)
    assert x.shape==(len(items),3,16) and np.isnan(x[~np.isin(np.arange(len(items)),train)]).all()
    return x


def affinity(a,b,va,vb):
    # a and b contain mass fractions. Integrate the smaller volume per slice on each axis.
    am=a*va[...,None,None]
    bm=b*vb[...,None,None]
    overlap=np.minimum(am,bm).sum(-1)
    bound=overlap/(va[...,None]+vb[...,None]-overlap)
    return bound


def screen():
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),profile=digest(Path('iter17_profiles.py')),
        pairs=digest(PAIRS/'report.json'),geometry=digest(BANK/'report.json'),seed=42,
        gate='coverage>=.99; proxy gain>=.010 and positive paired lower95. Fit only. Incomplete triples keep volume choice.',
        statistic='Choose largest min over axes of slice-volume similarity, compared with volume-ratio winner.'))
    items,train,attr,pairs,y=evidence()
    state('profiles',n=0)
    x=extract(items,train)
    h=x[pairs]
    v=np.exp(volume.log_volume(attr))[pairs]
    assert np.isfinite(v).all()
    qa,cb=v[:,0:1],v[:,1:]
    original=np.minimum(qa,cb)/np.maximum(qa,cb)
    valid=np.isfinite(h).all((1,2,3))
    new=original.copy()
    new[valid]=affinity(h[valid,0:1],h[valid,1:],qa[valid],cb[valid]).min(2)
    assert np.all(new>=0) and np.all(new<=original+1.e-8)
    small=cb.max(1)<=1.25*cb.min(1)
    base,proposed=[y[np.arange(len(y)),scores.argmax(1)] for scores in (original,new)]
    s=summary(base,proposed)
    ok=bool(valid.mean()>=.99 and s['delta']>=.01 and s['ci95'][0]>0)
    pin(OUT/'report.json',dict(n=len(y),passed=ok,known=s,similar_volumes=summary(base[small],proposed[small]),
        usable=int(valid.sum()),profiles=int(np.isfinite(x).all((1,2)).sum()),metric='Train mesh proxy, true geometry diagnostic only',
        gallery=digest(OUT/'gallery.npy'),protocol=digest(OUT/'protocol.json')))


if __name__=='__main__':
    os.umask(0o077)
    os.nice(15)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('prepare')
                screen()
                state('completed')
            except Exception:
                state('attention_required')
                raise

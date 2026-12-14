"""Matched reranking controls on train-only pairs. No query CAD feature enters inference."""
import os, time, fcntl
from pathlib import Path
import numpy as np
from bench_manifest import read, digest, publish
import iter5_rank as base
from iter5_pairs import NFIT, OUT as PAIRS, features
from iter5_voxel import population
from iter2_joint import pin
from iter8_material import OUT as BANK, I

OUT=I/'rank_geometry_stable'
MODES=('vision','matched','shuffled')


def state(phase):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def design(visual,geo,agreement,mode):
    assert geo.shape==(*visual.shape[:2],7) and agreement.shape==(*visual.shape[:2],3)
    if mode=='vision':geo=np.zeros_like(geo)
    elif mode=='shuffled':
        # Derangement in each query. Each of the two cyclic shifts has equal probability.
        shift=np.random.default_rng(42).integers(1,3,size=(len(geo),1))
        assert geo.shape[1]==3
        geo=geo[np.arange(len(geo))[:,None],(np.arange(3)+shift)%3]
    else:assert mode=='matched'
    interaction=(geo[...,None]*(1.-agreement[...,None,:])).reshape(*geo.shape[:2],-1)
    return np.concatenate([visual,geo,interaction],axis=-1)


def extract(x,pairs):
    target=np.repeat(pairs[:,0],3)
    index=pairs[:,1:].ravel()
    out=[]
    for start in range(0,len(target),96):
        sel=slice(start,start+96)
        a,b=x[target[sel]],x[index[sel]]
        visual,first=base.signals(a,b)
        u,v=a.astype(np.float32),b.astype(np.float32)
        prod=np.sum(u*v,axis=2)
        agreement=prod/(np.sum(u*u+v*v,axis=2)-prod+1.e-8)
        assert np.allclose(first,agreement@[.55,.30,.15],atol=.0001)
        out.append((visual,agreement))
    return [np.concatenate(t).reshape(len(pairs),3,-1).astype(float) for t in zip(*out)]


def learn():
    bank=read(BANK/'report.json')
    assert bank['passed'] and bank['gallery']==digest(BANK/'gallery.json')
    params=read(PAIRS/'report.json')
    for key in ('protocol','neighbors','labels'):
        assert params[key]==digest(PAIRS/(key+'.json'))
    assert digest(PAIRS/'neighbors.json')==read(I/'pair_overlap/report.json')['groups']
    pin(OUT/'protocol.json',dict(scripts={p:digest(Path(p)) for p in ['iter5_rank.py','iter8_material.py','iter8_rank.py']},
       seed=42,data=digest(PAIRS/'report.json'),bank=digest(BANK/'report.json'),treatments=list(MODES),
       added='seven candidate properties, times each of three visual channel mismatches. Zero or rotate controls.',
       test='All 2000 held-out choices sealed before evaluation. Secondary clean subset removes odd-ray labels only.',
       gate='matched minus vision >=.005, lower95 positive, above shuffled and first +.01, all and clean agree. OCCT required'))
    items,train,held=population()
    keys=read(BANK/'gallery.json')
    assert set(keys)=={items[i]['id'] for i in train}
    pairs=np.asarray(read(PAIRS/'neighbors.json'))
    assert pairs.shape==(NFIT+2000,4) and np.array_equal(pairs[NFIT:,0],held)
    assert set(pairs[:,1:].flat)<=set(train) and not set(pairs[:NFIT].flat).intersection(held)
    assert all(len(set(row))==4 for row in pairs)
    valid=np.array([v for v in keys.values() if v is not None])
    median=np.median(valid,axis=0)
    lookup=np.full((len(items),7),np.nan)
    for j in train:lookup[j]=keys[items[j]['id']] or median
    assert np.isnan(lookup[held]).all()
    geo=lookup[pairs[:,1:]]
    assert np.isfinite(geo).all()
    # Only fit labels from the training block are materialized for optimization.
    labels=read(PAIRS/'labels.json')[:NFIT]
    assert [q['i'] for q in labels]==pairs[:NFIT,0].tolist()
    scores=np.asarray([q['scores'] for q in labels])
    good=scores[:,:,1].max(1)<=.005*read(PAIRS/'protocol.json')['pose_grid']**2
    assert good.sum()==params['fit'] and good.sum()>=7500
    # Remove unstable training meshes in every arm. Held queries never enter this filter.
    good &= np.array([all(keys[items[j]['id']] is not None for j in row) for row in pairs[:NFIT]])
    assert good.sum()>=7000
    state('extract')
    vis,agree=extract(features(),pairs)
    assert np.isfinite(vis).all()
    first=agree@[.55,.30,.15]
    assert (first.max(1)-first[:,0]).max()<1.e-4
    picks={}
    weights={}
    for mode in MODES:
        state('fit_'+mode)
        x=design(vis,geo,agree,mode)
        model=base.fit(x[:NFIT][good],scores[good,:,0])
        value=base.predict(x[NFIT:],model)
        assert value.shape==(2000,3) and np.isfinite(value).all()
        picks[mode]=value.argmax(1).tolist()
        f=OUT/(mode+'.npz')
        if not f.exists():
            with f.with_suffix('.tmp').open('wb') as t:np.savez(t,**model)
            f.with_suffix('.tmp').replace(f)
        with np.load(f,allow_pickle=False) as db:
            assert np.allclose(value,base.predict(x[NFIT:],db),atol=1.e-9)
        weights[mode]=digest(f)
    exposure=np.isin(pairs[NFIT:,1:],pairs[:NFIT][good].ravel()).sum(1)
    pin(OUT/'sealed.json',dict(queries=held.tolist(),picks=picks,weights=weights,median=median.tolist(),fit=int(good.sum()),
         imputed_candidates=sum(keys[items[j]['id']] is None for j in pairs[NFIT:,1:].flat),
         seen=exposure.tolist(),protocol=digest(OUT/'protocol.json')))


def summary(y,picks):
    pred={k:y[np.arange(len(y)),p] for k,p in picks.items()}
    pred.update(first=y[:,0],upper=y.max(1))
    ref=pred['vision']
    draws=np.random.default_rng(42).integers(len(y),size=(10000,len(y)),dtype=np.int32)
    def paired(z):
        diff=z-ref
        loss=diff[diff<-.30]
        return dict(mean=float(z.mean()),delta=float(diff.mean()),gain=int(sum(diff>1.e-6)),hurt=int(sum(diff< -1.e-6)),
            severe=int(len(loss)),severe_sum=float(loss.sum()),ci95=np.quantile(diff[draws].mean(1),[.025,.975]).tolist())
    result={k:paired(v) for k,v in pred.items()}
    item=result['matched']
    ok=item['delta']>=.005 and item['ci95'][0]>0 and item['mean']>result['shuffled']['mean'] and item['mean']>=result['first']['mean']+.01
    return dict(n=len(y),scores=result,passed=ok)


def evaluate():
    state('assessment')
    seal=read(OUT/'sealed.json')
    assert seal['protocol']==digest(OUT/'protocol.json')
    labels=read(PAIRS/'labels.json')[NFIT:]
    assert len(labels)==2000 and [r['i'] for r in labels]==seal['queries']
    data=np.asarray([r['scores'] for r in labels])
    assert data.shape==(2000,3,2) and np.isfinite(data).all()
    clean=data[:,:,1].max(1)<=.005*read(PAIRS/'protocol.json')['pose_grid']**2
    assert clean.sum()==read(PAIRS/'report.json')['internal'] and clean.sum()>=1900
    y=data[:,:,0]
    picks={k:np.array(v) for k,v in seal['picks'].items()}
    allrows=summary(y,picks)
    qualified=summary(y[clean],{k:p[clean] for k,p in picks.items()})
    active=np.array(seal['seen'])
    by_exposure={}
    for n in range(4):
        take=np.where(active==n)[0]
        if len(take):
            by_exposure[str(n)]=dict(n=len(take),means={key:float(y[take,p[take]].mean()) for key,p in picks.items()})
    publish(OUT/'report.json',dict(metric='train mesh proxy, not OCCT',all=allrows,clean=qualified,
          fit=seal['fit'],imputed_candidates=seal['imputed_candidates'],
          advance=allrows['passed'] and qualified['passed'],by_exposure=by_exposure,seal=digest(OUT/'sealed.json')))


def run():
    for stage in (BANK,PAIRS):
        state('wait_'+stage.name)
        with (stage/'lock').open('r') as f:
            fcntl.flock(f,fcntl.LOCK_SH)
            assert read(stage/'state.json')['phase']=='completed'
    if not read(BANK/'report.json')['passed']:
        state('geometry_not_confirmed')
        return
    learn()
    evaluate()
    state('completed')


if __name__=='__main__':
    os.umask(0o077)
    os.nice(13)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').is_file():
            try:run()
            except Exception:
                state('attention_required')
                raise

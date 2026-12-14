"""Controlled train-only ranking experiment with fixed candidate triples."""
import fcntl, hashlib, os, time
from pathlib import Path
import numpy as np
from bench_manifest import read, digest, publish
from iter2_joint import pin
from iter5_pairs import NFIT, OUT as PAIRS, features
from iter5_voxel import population
from iter9_neighbors import models, rank, BANK, I
from iter9_selective import summary
import iter14_hull as hull
import iter14_volume as volume

OUT=I/'hull_volume_train'
MODES=('zero','shuffled','hull','volume','both')


def state(phase,**kw):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**kw))


def extra_features(images,pairs,geometry,z,progress=False):
    occupied=[]
    for i in range(0,len(images),64):
        occupied.append(hull.hull(images[i:i+64]))
        if progress and i%1024==0:state('backproject',n=i)
    shells=np.concatenate(occupied)
    assert len(shells)==len(images) and shells.dtype==np.uint8
    del occupied
    if progress:
        pin(OUT/'shells.json',dict(n=len(images),empty=int(sum(shells.max((1,2,3))==0))))
    a=np.repeat(pairs[:,0],3)
    b=pairs[:,1:].ravel()
    cues=[]
    for i in range(0,len(a),96):
        s=slice(i,i+96)
        cues.append(hull.compare(shells[a[s]],shells[b[s]]))
        if progress and i%3072==0:state('compare',n=i)
    v=volume.compare(z[a],geometry.reshape(-1,7))
    c=np.column_stack((np.concatenate(cues),v)).reshape(len(pairs),3,-1)
    assert np.isfinite(c).all()
    return c.astype(float)


def augment(x,e,mode):
    assert e.shape[:2]==x.shape[:2] and e.shape[1]==3 and mode in MODES
    e=e.copy()
    if mode=='zero':e[:]=0
    if mode=='shuffled':
        shifts=np.random.default_rng(42).integers(1,3,size=(len(e),1))
        e=e[np.arange(len(e))[:,None],(np.arange(3)+shifts)%3]
    if mode=='hull':e[:,:,-1]=0
    if mode=='volume':e[:,:,:-1]=0
    return np.concatenate([x,e],axis=2)


def save(name,m):
    path=OUT/(name+'.npz')
    if not path.exists():
        with path.with_suffix('.tmp').open('wb') as f:np.savez(f,**m)
        path.with_suffix('.tmp').replace(path)
    with np.load(path,allow_pickle=False) as data:
        assert all(np.allclose(m[k],data[k],atol=1.e-9,rtol=1.e-8) for k in m)
    return digest(path)


def inputs():
    db,median=models()
    assert digest(BANK/'gallery.json')==read(BANK/'report.json')['gallery']
    assert digest(PAIRS/'report.json')==read(rank.OUT/'protocol.json')['data']
    for k in ('neighbors','labels','protocol'):
        assert digest(PAIRS/(k+'.json'))==read(PAIRS/'report.json')[k]
    audit=read(I/'pair_overlap/report.json')
    assert audit['groups']==digest(PAIRS/'neighbors.json') and not audit['shared_ids']
    assert not audit['rgb']['shared_keys'] and not audit['desc']['shared_keys']
    items,train,held=population()
    pairs=np.asarray(read(PAIRS/'neighbors.json'))
    assert pairs.shape==(NFIT+2000,4) and np.array_equal(pairs[NFIT:,0],held)
    assert set(pairs[:,1:].flat)<=set(train) and not set(pairs[:NFIT].flat).intersection(held)
    g=read(BANK/'gallery.json')
    geo=np.full((len(items),7),np.nan)
    for j in train:
        v=g[items[j]['id']]
        if v is not None:geo[j]=v
    assert np.isnan(geo[held]).all()
    candidates=geo[pairs[:,1:]]
    fit=np.array([x['scores'] for x in read(PAIRS/'labels.json')[:NFIT]])
    good=fit[:,:,1].max(1)<=.005*read(PAIRS/'protocol.json')['pose_grid']**2
    good &= np.isfinite(geo[pairs[:NFIT]]).all((1,2))
    assert good.sum()==read(rank.OUT/'report.json')['fit']==7985
    candidates=np.where(np.isnan(candidates),np.asarray(median),candidates)
    images=features()
    aux=np.setdiff1d(train,pairs[:,0])
    assert len(aux)==9804
    keys=[hashlib.sha256(v).digest() for v in images]
    omitted={keys[j] for j in pairs[:,0]}
    ids=np.asarray([j for j in aux if keys[j] not in omitted])
    masked=np.full_like(geo,np.nan)
    masked[ids]=geo[ids]
    assert np.isnan(masked[pairs[:,0]]).all() and not set(ids).intersection(pairs[:,0])
    return db['matched'],images,pairs,masked,ids,candidates,good,fit[:,:,0]


def train():
    files=['iter14_rank.py','iter14_hull.py','iter14_volume.py','iter8_rank.py','iter5_rank.py','iter5_pairs.py',
           'iter9_neighbors.py','iter9_selective.py','camera_symmetry.py']
    pin(OUT/'protocol.json',dict(scripts={p:digest(Path(p)) for p in files},seed=42,
        held='2000 queries, identical 3 candidates. Volume estimator only uses non-query library labels.',
        source=digest(PAIRS/'report.json'),reference=digest(rank.OUT/'report.json'),modes=list(MODES),
        gate='both >= matched+.005, paired lower95>0 and >zero and >shuffled. All and clean. No fallback.',
        transfer='Dev-Mine200 delta>=.01 lower95>0 over matched. Dev60 >=matched and +.01 over original. No validity losses or timeouts.'))
    base,images,pairs,masked,ids,g,good,y=inputs()
    state('replay')
    vis,agree=rank.extract(images,pairs)
    x=rank.design(vis,g,agree,'matched')
    choices=rank.base.predict(x[NFIT:],base).argmax(1)
    assert choices.tolist()==read(rank.OUT/'sealed.json')['picks']['matched']
    state('volume')
    z,est=volume.fit(images,masked,ids)
    weights={'estimator':save('estimator',est)}
    assert np.isfinite(z).all() and np.allclose(z[pairs[-5:,0]],volume.predict(images[pairs[-5:,0]],est))
    cues=extra_features(images,pairs,g,z,True)
    picks={'matched':choices.tolist()}
    for mode in MODES:
        state('fit_'+mode)
        xx=augment(x,cues,mode)
        model=rank.base.fit(xx[:NFIT][good],y[good])
        pred=rank.base.predict(xx[NFIT:],model)
        assert pred.shape==(2000,3) and np.isfinite(pred).all()
        picks[mode]=pred.argmax(1).tolist()
        weights[mode]=save(mode,model)
    pin(OUT/'sealed.json',dict(picks=picks,weights=weights,queries=pairs[NFIT:,0].tolist(),
        protocol=digest(OUT/'protocol.json'),screened=len(ids),volume_fit=int(est['n_fit']),
        geometry_fit=int(good.sum()),extra=cues.shape[2]))


def evaluate():
    lock=read(OUT/'sealed.json')
    proto=read(OUT/'protocol.json')
    assert lock['protocol']==digest(OUT/'protocol.json')
    assert all(digest(Path(k))==v for k,v in proto['scripts'].items())
    assert all(digest(OUT/(k+'.npz'))==v for k,v in lock['weights'].items())
    assert proto['source']==digest(PAIRS/'report.json') and digest(PAIRS/'labels.json')==read(PAIRS/'report.json')['labels']
    rows=read(PAIRS/'labels.json')[NFIT:]
    assert [r['i'] for r in rows]==lock['queries']
    values=np.array([r['scores'] for r in rows])
    clean=values[:,:,1].max(1)<=.005*read(PAIRS/'protocol.json')['pose_grid']**2
    scores={k:values[np.arange(len(rows)),idx,0] for k,idx in lock['picks'].items()}
    def stats(mask):
        a=scores['matched'][mask]
        t={k:summary(a,scores[k][mask]) for k in MODES}
        b=t['both']
        return dict(t,passed=bool(b['delta']>=.005 and b['ci95'][0]>0 and
                    b['new']>max(t['shuffled']['new'],t['zero']['new'])))
    allrows,stable=stats(np.ones(len(rows),bool)),stats(clean)
    pin(OUT/'report.json',dict(all=allrows,consistent=stable,passed=allrows['passed'] and stable['passed'],
        metric='train mesh ray interval overlap, 96 square, not OCCT',seal=digest(OUT/'sealed.json'),
        protocol=lock['protocol'],n=len(rows),n_fit=lock['geometry_fit'],volume_fit=lock['volume_fit'],
        excluded_duplicates=9804-lock['screened'],extra=lock['extra']))


if __name__=='__main__':
    os.umask(0o077)
    os.nice(14)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('prepare')
                if not (OUT/'sealed.json').exists():train()
                state('assess')
                evaluate()
                state('completed')
            except Exception:
                state('attention_required')
                raise

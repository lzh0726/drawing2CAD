"""Expand the frozen geometry ranker's candidate set on held-out training images only."""
import fcntl, os, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from bench_manifest import digest, read, publish
from iter2_joint import pin
from iter5_pairs import NFIT, OUT as PAIRS, features
from iter5_voxel import population, meshes
from iter8_material import I, OUT as BANK
from iter9_neighbors import models, rank
from iter9_selective import summary
import iter5_interval as proxy

OUT=I/'wide_rank_train_v2'
START=160
COUNT=2000-START
K=24
BLOCK=160


def state(phase,**kw):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**kw))


def shortlist(x,train,query):
    # Reproduce the original 16 px shortlist and 32 px tie-breaking, retaining 24.
    y=x.reshape(len(x),3,8,16,2,16,2).mean((4,6),dtype=np.float32).reshape(len(x),3,-1)
    bank=[np.ascontiguousarray(y[train,k]) for k in range(3)]
    norm=[np.square(b).sum(1) for b in bank]
    weights=np.array([.55,.30,.15],dtype=np.float32)
    rows=[]
    for start in range(0,len(query),BLOCK):
        src=query[start:start+BLOCK]
        matrix=np.zeros((len(src),len(train)),np.float32)
        for k,w in enumerate(weights):
            a=y[src,k]
            dot=a@bank[k].T
            matrix+=w*dot/(np.square(a).sum(1)[:,None]+norm[k][None,:]-dot+1.e-6)
        take=np.argpartition(-matrix,48,axis=1)[:,:48]
        for i,indices in zip(src,take):
            ids=train[np.sort(indices)]
            u=x[i].astype('float32')
            v=x[ids].astype('float32')
            dot=np.einsum('ij,kij->ki',u,v)
            sim=((dot/(np.square(u).sum(1)+np.einsum('kij,kij->ki',v,v)-dot+1.e-6))*weights).sum(1)
            seen={x[i].tobytes()}
            picks=[]
            for j in ids[np.argsort(-sim,kind='stable')]:
                key=x[j].tobytes()
                if key in seen:continue
                seen.add(key)
                picks.append(int(j))
                if len(picks)==K:break
            assert len(picks)==K
            rows.append(picks)
        state('shortlist',n=len(rows))
    return np.asarray(rows)


def select(items,train,held):
    model,median=models()
    assert digest(PAIRS/'neighbors.json')==read(I/'pair_overlap/report.json')['groups']
    p=read(PAIRS/'report.json')
    assert all(p[f]==digest(PAIRS/(f+'.json')) for f in ('protocol','neighbors'))
    assert read(PAIRS/'protocol.json')['coarse']==48
    assert digest(BANK/'gallery.json')==read(BANK/'report.json')['gallery']
    data=read(BANK/'gallery.json')
    assert set(data)=={items[i]['id'] for i in train}
    assert not set(train).intersection(held) and len(held)==2000
    pairs=np.asarray(read(PAIRS/'neighbors.json'))
    assert np.array_equal(pairs[NFIT:,0],held) and not np.isin(held,pairs[:NFIT]).any()
    assert read(rank.OUT/'sealed.json')['queries']==held.tolist()
    assert digest(Path('iter5_interval.py'))==read(proxy.OUT/'protocol.json')['script']
    assert read(proxy.OUT/'report.json')['passed']
    pin(OUT/'protocol.json',dict(scripts={k:digest(Path(k)) for k in ('iter12_width.py','iter5_interval.py',
         'iter5_pairs.py','iter5_rank.py','iter8_rank.py','iter9_neighbors.py')},
        queries='held[160:2000]; disjoint from 160 scale probes. Development simulation only.',
        weights=digest(rank.OUT/'matched.npz'),data=digest(PAIRS/'report.json'),training=digest(rank.OUT/'report.json'),
        treatment='matched geometry model, only count of candidates changes. First 3 vs first 24; 8 secondary.',
        metric='96-grid interval IoU proxy, not official OCCT',seed=42,
        gate='K24 vs K3 gain >=.010, paired lower 95>0, all 1840 and low-odd-ray sensitivity both. No fallback to K8.'))
    x=features()
    # Match the original batch boundaries, including where training batches ended.
    first=NFIT+START
    start=first//BLOCK*BLOCK
    ids=shortlist(x,train,pairs[start:,0])[first-start:]
    assert ids.shape==(COUNT,K) and np.isin(ids,train).all()
    assert np.array_equal(ids[:,:3],pairs[first:,1:])
    geometry=np.full((len(x),7),np.nan)
    for j in train:geometry[j]=data[items[j]['id']] or median
    assert np.isnan(geometry[held]).all()
    targets=held[START:]
    groups=np.column_stack((np.repeat(targets,K//3),ids.reshape(-1,3)))
    vis,agree=rank.extract(x,groups)
    values=rank.design(vis,geometry[groups[:,1:]],agree,'matched')
    pred=rank.base.predict(values,model['matched']).reshape(COUNT,K)
    assert np.isfinite(pred).all()
    winners={str(k):pred[:,:k].argmax(1).tolist() for k in (3,8,24)}
    assert winners['3']==read(rank.OUT/'sealed.json')['picks']['matched'][START:]
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),ids=ids.tolist(),
        targets=targets.tolist(),winners=winners,geometry_missing=int(np.sum([data[items[j]['id']] is None for j in set(ids.flat)]))))


def measure(items):
    lock=read(OUT/'sealed.json')
    assert lock['protocol']==digest(OUT/'protocol.json')
    proto=read(OUT/'protocol.json')
    assert all(digest(Path(k))==v for k,v in proto['scripts'].items())
    assert proto['data']==digest(PAIRS/'report.json')
    assert read(PAIRS/'report.json')['labels']==digest(PAIRS/'labels.json')
    prior=read(PAIRS/'labels.json')[NFIT+START:]
    targets=lock['targets']
    assert len(targets)==len(prior)==COUNT and [a['i'] for a in prior]==targets
    chosen=np.array([lock['winners'][str(k)] for k in (3,8,24)]).T
    ids=np.asarray(lock['ids'])
    tasks=sorted({(i,int(j)) for i,row in enumerate(chosen) for j in row if j>=3})
    requested={v for i,j in tasks for v in [targets[i],int(ids[i,j])]}
    state('load_mesh',n=0,requested=len(requested),pairs=len(tasks))
    blobs=dict(meshes(items,sorted(requested)))
    assert set(blobs)==requested
    def job(key):
        i,j=key
        res=proxy.poses(proxy.geom(blobs[ids[i,j]]),proxy.geom(blobs[targets[i]]))
        return [max(res['scores']),res['odd_max']]
    evaluated={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0,len(tasks),32):
            block=tasks[start:start+32]
            dst=OUT/'blocks'/(str(start)+'.json')
            if not dst.exists():
                pin(dst,dict(seal=digest(OUT/'sealed.json'),block=block,results=list(pool.map(job,block))))
            cache=read(dst)
            assert cache['seal']==digest(OUT/'sealed.json') and cache['block']==[list(k) for k in block]
            assert len(cache['results'])==len(block)
            evaluated.update(zip(block,cache['results']))
            state('score',n=len(evaluated),pairs=len(tasks))
    values=np.array([[prior[i]['scores'][j] if j<3 else evaluated[i,j] for j in row] for i,row in enumerate(chosen)])
    assert values.shape==(COUNT,3,2) and np.isfinite(values).all() and 0<=values[:,:,0].min()<=values[:,:,0].max()<=1.000001
    pin(OUT/'paired.json',values.tolist())
    clean=(values[:,:,1].max(1)<=.005*proxy.N**2)
    assert clean.sum()>=.90*COUNT
    def compare(mask):
        a,b,c=values[mask,:,0].T
        return dict(k8=summary(a,b),k24=summary(a,c),k8_extra=int(sum(chosen[mask,1]>=3)),
             k24_extra=int(sum(chosen[mask,2]>=3)),k24_beyond8=int(sum(chosen[mask,2]>=8)))
    total=compare(np.ones(COUNT,bool))
    filtered=compare(clean)
    positive=all(z['k24']['delta']>=.01 and z['k24']['ci95'][0]>0 for z in (total,filtered))
    pin(OUT/'report.json',dict(all=total,consistent_rays=filtered,new_pairs=len(tasks),passed=positive,
        seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json'),protocol=digest(OUT/'protocol.json'),
        metric=proto['metric']))
    state('completed',n=COUNT)


if __name__=='__main__':
    os.umask(0o077)
    os.nice(13)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('prepare')
                items,train,held=population()
                if not (OUT/'sealed.json').exists():select(items,train,held)
                measure(items)
            except Exception:
                state('attention_required')
                raise

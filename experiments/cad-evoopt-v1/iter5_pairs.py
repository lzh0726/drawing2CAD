"""Generate supervision from disjoint train meshes for an image-only similarity reranker."""
import fcntl
import os
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from bench_manifest import RUN, SIM, digest, read, publish
from iter2_joint import pin
from iter5_voxel import POOL, CACHE, population, meshes
import iter5_interval as sim

OUT=RUN/'iteration2/interval_pairs'
AUX=Path('/data/lzh/cache/cad_evoopt_v1/interval_pairs')
NFIT=8192
K=3
BLOCK=48


def state(phase,**more):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**more))


def features():
    x=np.concatenate([np.load(CACHE/(str(i)+'.npy'),allow_pickle=False) for i in range(0,20000,400)])
    assert x.shape==(20000,3,8192) and x.dtype==np.uint8
    return x


def shortlist(x,queries,train):
    # Coarse ordered multi-view shortlist at 16 pixels. Exact rerank at 32.
    y=x.reshape(len(x),3,8,16,2,16,2).mean((4,6),dtype=np.float32).reshape(len(x),3,-1)
    bank=[np.ascontiguousarray(y[train,k]) for k in range(3)]
    norm=[np.square(b).sum(1) for b in bank]
    weights=np.array([.55,.30,.15],dtype=np.float32)
    pairs=[]
    for start in range(0,len(queries),160):
        src=queries[start:start+160]
        sc=np.zeros((len(src),len(train)),np.float32)
        for k,w in enumerate(weights):
            a=y[src,k]
            prod=a@bank[k].T
            sc+=w*prod/(np.square(a).sum(1)[:,None]+norm[k][None,:]-prod+1.e-6)
        take=np.argpartition(-sc,48,axis=1)[:,:48]
        for i,indices in zip(src,take):
            opts=train[np.sort(indices)]
            u=x[i].astype('float32')
            v=x[opts].astype('float32')
            dot=np.einsum('ij,kij->ki',u,v)
            value=((dot/(np.square(u).sum(1)+np.einsum('kij,kij->ki',v,v)-dot+1.e-6))*weights).sum(1)
            used={x[i].tobytes()}
            chosen=[]
            for j in opts[np.argsort(-value,kind='stable')]:
                key=x[j].tobytes()
                if key in used:continue
                used.add(key)
                chosen.append(int(j))
                if len(chosen)==K:break
            assert len(chosen)==K and int(i) not in chosen
            pairs.append([int(i),*chosen])
        state('shortlist',n=len(pairs),queries=len(queries))
    return pairs


def create_pairs(items,train,hold):
    queries=np.concatenate([train[40:40+NFIT],hold])
    assert len(queries)==NFIT+2000 and not set(train).intersection(hold)
    f=OUT/'neighbors.json'
    if not f.exists():
        x=features()
        from iter2_retrieval import features as encode
        for j in np.arange(0,len(x),400):assert np.array_equal(x[j],encode(items[j]))
        pairs=shortlist(x,queries,train)
        pin(f,pairs)
    groups=read(f)
    assert np.array_equal(np.array(groups)[:,0],queries)
    allowed=set(train)
    assert all(len(row)==len(set(row))==K+1 and set(row[1:])<=allowed for row in groups)
    return groups


def generate(items,groups):
    state('read_mesh')
    unique={i for g in groups for i in g}
    blobs=dict(meshes(items,unique))
    assert set(blobs)==unique
    pin(OUT/'source.json',dict(neighbors=digest(OUT/'neighbors.json'),protocol=digest(OUT/'protocol.json'),n=len(unique)))
    def one(group):
        i,*near=group
        target=sim.geom(blobs[i])
        results=[]
        for j in near:
            val=sim.poses(sim.geom(blobs[j]),target)
            best=max(val['scores'])
            assert np.isfinite(best) and 0<=best<=1.000001
            results.append((best,val['odd_max']))
        return dict(i=i,scores=results)
    with ThreadPoolExecutor(max_workers=4) as workers:
        for start in range(0,len(groups),BLOCK):
            part=groups[start:start+BLOCK]
            path=AUX/f'{start}.json'
            if not path.exists():pin(path,list(workers.map(one,part)))
            block=read(path)
            assert [v['i'] for v in block]==[g[0] for g in part]
            state('training_labels',n=start+len(part),total=len(groups),pairs=(start+len(part))*K)
    data=[v for i in range(0,len(groups),BLOCK) for v in read(AUX/f'{i}.json')]
    labels=np.array([v['scores'] for v in data])
    assert labels.shape==(len(groups),K,2)
    keep=(labels[:,:,1].max(1)<=.005*sim.N**2)
    pin(OUT/'labels.json',data)
    publish(OUT/'report.json',dict(n=len(data),fit=int(keep[:NFIT].sum()),internal=int(keep[NFIT:].sum()),
        excluded_odd=int((~keep).sum()),train_mesh_count=len(unique),source=digest(OUT/'source.json'),
        protocol=digest(OUT/'protocol.json'),labels=digest(OUT/'labels.json'),neighbors=digest(OUT/'neighbors.json')))
    state('completed')


def run():
    assert read(sim.OUT/'report.json')['passed']
    check=read(sim.OUT/'protocol.json')
    assert digest(sim.OUT/'protocol.json')==read(sim.OUT/'report.json')['protocol']
    assert digest(Path(sim.__file__))==check['script']
    items,train,hold=population()
    pin(OUT/'protocol.json',dict(source=digest(POOL),script=digest(Path(__file__)),mesh_check=digest(sim.OUT/'report.json'),
         fit=NFIT,held_out_queries=2000,bank=len(train),sample_order='seed 42 held-out first, omit first 40 fit queries',
         pose_grid=sim.N,block=BLOCK,k=K,coarse=48,odd_fraction_max=.005,
         criterion='paired proxy improvement >= .01 on held out 2000, lower95 > 0; require independent OCCT after this'))
    groups=create_pairs(items,train,hold)
    generate(items,groups)


if __name__=='__main__':
    os.umask(0o077)
    os.nice(14)
    OUT.mkdir(parents=True,exist_ok=True)
    AUX.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:run()
            except Exception:
                state('attention_required')
                raise

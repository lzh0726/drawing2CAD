"""Independent data-size ablation. Only verified training meshes and images, no program labels."""
import fcntl,hashlib,os,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import Counter
from pathlib import Path
import numpy as np

from bench_manifest import SIM,digest,read,publish
from iter2_joint import pin
from iter5_voxel import population,meshes,TRAIN
from iter5_pairs import features as pixels
from no_retrieval_data64 import ROOT,CACHE,image,label
from no_retrieval_fresh import coarse,near,signature

OUT=ROOT.parent/'scale64_v1'
STORE=CACHE.parent/OUT.name
SPLIT=ROOT.parents[1]/'iteration2/learned_material_v2/split.json'


def h(v):return hashlib.sha256(np.ascontiguousarray(v)).hexdigest()


def progress(phase,**kw):
    publish(OUT/'prepare.json',dict(pid=os.getpid(),phase=phase,at=time.time(),**kw))


def setup():
    plan=read(ROOT/'dataset_protocol.json')
    receipt=read(ROOT/'dataset.json')
    assert digest(ROOT/'dataset_protocol.json')==receipt['protocol'] and digest(SPLIT)==plan['source']
    assert digest(ROOT/'indices.json')==receipt['indices'] and digest(SIM/'split_audit.json')==plan['audit']
    assert digest(SIM/'retrieval/pool20k.jsonl')==plan['index']
    assert not any(read(SIM/'split_audit.json')['intersections'].values())
    assert all(digest(Path(k))==v for k,v in plan['code'].items())
    items,train,held=population()
    split=read(SPLIT)
    prev=split['train']+split['check']
    more=list(map(int,train[40:8232]))
    assert len(set(prev+more+held.tolist()))==9640+8192+2000
    assert len(set(items[i]['id'] for i in prev+more+held.tolist()))==len(prev)+len(more)+len(held)
    inds=read(ROOT/'indices.json')
    assert len(inds['train'])==9223 and len(inds['check'])==382
    assert set(inds['train']).isdisjoint(inds['check'])
    assert all(digest(CACHE/(k+'.npy'))==v for k,v in receipt['hashes'].items())
    assert all(items[i]['reference_status']=='valid' for i in more)
    return items,prev,more,held,inds


def run():
    t=time.time()
    progress('verify')
    items,prev,more,held,inds=setup()
    pin(OUT/'data_protocol.json',dict(old=digest(ROOT/'dataset.json'),split=digest(SPLIT),train_candidates=8192,
         receipt=digest(SIM/'split_audit.json'),index=digest(SIM/'retrieval/pool20k.jsonl'),seed=42,
         source='Previously verified training pool, population() train[40:8232]. Exclude all 2000 held indices and 9640 prior rows. No neighboring pairs, scores or retrieval labels.',
         split_rule='Check set unchanged. Remove exact input, STL, grid duplicates and >=.97 soft IoU at 16^3 under 48 signed axis permutations against 382 auxiliary check cases from BOTH arms. Keep first accepted item per exact new duplicate.',
         exclusions='Two invalid original verification items never reused. Exclude cached 32px matches to held photos. Separate fresh validation required after scale-up.',
         scripts={k:digest(Path(k)) for k in [Path(__file__).name,'no_retrieval_data64.py','no_retrieval_fresh.py','iter5_pairs.py','iter5_voxel.py']}))
    xx,yy=[np.load(CACHE/(q+'.npy'),mmap_mode='r',allow_pickle=False) for q in ('images','fields')]
    validation=inds['check']
    checks=[coarse(yy[i]) for i in validation]
    keys=np.stack([signature(v) for v in checks])
    assert near(checks[0].transpose(2,0,1)[::-1],checks,keys)
    raw_ids=[prev[i] for i in validation]
    hashes={i:hashlib.sha256(buf).hexdigest() for i,buf in meshes(items,raw_ids)}
    assert set(hashes)==set(raw_ids)
    bank=[set(map(h,xx[validation])),set(hashes.values()),set(map(h,yy[validation]))]
    photo=pixels()
    guarded=set(map(h,photo[held]))
    guarded.update(h(photo[prev[i]]) for i in validation)
    def reject(v):
        return near(coarse(v),checks,keys)
    old=[]
    removed=Counter()
    progress('clean_original')
    for i in inds['train']:
        if h(photo[prev[i]]) in guarded:removed['pixel']+=1
        elif reject(yy[i]):removed['shape']+=1
        else:old.append(i)
    assert len(old)>7500
    pset=guarded|{h(photo[prev[i]]) for i in old}
    for i in old:
        bank[0].add(h(xx[i]))
        bank[2].add(h(yy[i]))
    progress('new_train',clean=len(old))
    pos={i:j for j,i in enumerate(more)}
    x=np.zeros((len(more),3,8,64,64),np.uint8)
    y=np.zeros((len(more),64,64,64),np.uint8)
    def sample(i,raw):
        j=pos[i]
        if h(photo[i]) in pset:return i,'duplicate_input32'
        if not raw:return i,'empty_mesh'
        v,boxes=image(items[i],True)
        a=label(raw,boxes)
        if a is None:return i,'invalid_registration'
        g=a[0]
        if reject(g):return i,'near_check'
        x[j],y[j]=v,g
        return i,(h(v),hashlib.sha256(raw).hexdigest(),h(g))
    obs={}
    with ThreadPoolExecutor(8) as ex:
        work=[ex.submit(sample,i,raw) for i,raw in meshes(items,more)]
        for f in as_completed(work):
            i,res=f.result()
            assert i not in obs
            obs[i]=res
            if not len(obs)%250:progress('new_train',n=len(obs),total=len(more),clean=len(old))
    assert set(obs)==set(more)
    extra=[]
    dropped=Counter()
    for i in more:
        val=obs[i]
        if isinstance(val,str):
            dropped[val]+=1
            continue
        if h(photo[i]) in pset or any(k in group for k,group in zip(val,bank)):
            dropped['duplicate']+=1
            continue
        pset.add(h(photo[i]))
        for k,group in zip(val,bank):group.add(k)
        extra.append(i)
    assert len(extra)>5000 and len(extra)+sum(dropped.values())==len(more)
    assert set(extra).isdisjoint(prev+held.tolist()) and set(old).isdisjoint(validation)
    assert not ({h(photo[i]) for i in extra+[prev[v] for v in old]}&guarded)
    progress('write')
    values={}
    rows=[pos[i] for i in extra]
    for name,a in [('images',x),('fields',y)]:
        file=STORE/(name+'.npy')
        tmp=file.with_suffix('.pending')
        data=a[rows]
        assert data.reshape(len(data),-1).any(axis=1).all()
        with tmp.open('wb') as f:np.save(f,data,allow_pickle=False)
        if file.exists():
            assert digest(file)==digest(tmp)
            tmp.unlink()
        else:tmp.replace(file)
        values[name]=digest(file)
    pin(OUT/'indices.json',dict(original=old,extra_pool_indices=extra,check=validation))
    pin(OUT/'dataset.json',dict(original=len(old),extra=len(extra),expanded=len(extra)+len(old),check=len(validation),
        indices=digest(OUT/'indices.json'),hashes=values,removed_original=dict(removed),rejected_extra=dict(dropped),
        excluded_previous_queries=len(held),overlap_ids=0,overlap_with_check_by_shape=0,protocol=digest(OUT/'data_protocol.json'),
        seconds=time.time()-t))
    progress('ready')


if __name__=='__main__':
    assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
    os.umask(0o077)
    STORE.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'prepare.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'dataset.json').exists():run()

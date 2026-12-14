"""Evaluation preparation only. Model, candidates and scores are unavailable here."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,itertools,os,fcntl,random
import numpy as np
import pyarrow.parquet as pq

from bench_manifest import RUN,read,lines,digest,write,publish
from iter2_joint import pin
from iter20_data import reserve,ix,sa,idhash
from no_retrieval_data64 import image,label,CACHE,ROOT as TRAIN64

OUT=RUN/'no_retrieval/fresh128_v1/split'
ASSETS=CACHE.parent/'fresh128_v1'
PREVIOUS=RUN/'iteration2/confirm512/data'
N,DRAW,SEED=128,256,20261215


def state(phase,**kw):
    publish(OUT/'state.json',dict(pid=os.getpid(),phase=phase,**kw))


def coarse(x):
    a=len(x)//16
    return x.reshape(16,a,16,a,16,a).mean((1,3,5),dtype=np.float32)


def signature(a):
    # Sorting all marginal bins gives a lower bound on L1 for any signed axis permutation.
    return np.sort(np.concatenate([a.sum(q) for q in ((0,1),(1,2),(0,2))]))


def near(x,library,keys):
    # L1 <= (1-J)/(1+J)*(m1+m2) is necessary and sufficient for soft IoU >= J.
    t=.97
    k=signature(x)
    total=keys.sum(1)+k.sum()
    options=np.flatnonzero(abs(keys-k).sum(1)<=total*((1-t)/(1+t)+1.e-6))
    for j in options:
        y=library[j]
        limit=(y.sum()+x.sum())*((1-t)/(1+t)+1.e-6)
        for order in itertools.permutations(range(3)):
            u=x.transpose(order)
            for signs in itertools.product((1,-1),repeat=3):
                if abs(u[::signs[0],::signs[1],::signs[2]]-y).sum()<=limit:return True
    return False


def generate():
    state('membership')
    # Only sealed enrollment hashes and identifiers are used for test exclusion.
    groups,past=reserve()
    old=read(PREVIOUS/'report.json')
    assert digest(PREVIOUS/'report.json')=='2c30fd4dd4f9b2656af7bed21c1053246b11a95bf87b2f19c08f4318ef9050fb'
    assert digest(PREVIOUS/'draw.json')==old['sampled'] and len(groups['test500'])==500
    former=read(PREVIOUS/'draw.json')['rows']
    groups['previous_draw']={q['id'] for q in former}
    assert len(groups['previous_draw'])==640
    pin(OUT/'protocol.json',dict(seed=SEED,n=N,draw=DRAW,version='unseen official validation split, evaluation only',
        exclusion='Five recorded cohorts by ID plus all 640 of previous draw. Byte-exact ordered RGB vs training index, Dev, Val and previous draw. Coarse 16-cubed soft IoU >= .97 under any of 48 signed axis permutations vs both auxiliary datasets and within split. No model outputs used.',
        eligibility='First 128 eligible in fixed random order. Valid STEP, mesh consistency for shape deduplication; report discarded counts. No adaptive replacement after selection.',
        index=digest(ix.TRAIN/'source_index.json'),past=digest(PREVIOUS/'report.json'),
        hashes={n:digest(Path(n)) for n in ['no_retrieval_fresh.py','no_retrieval_data64.py','iter20_data.py','iter2_index.py']}))
    locations={}
    val=[e for e in read(ix.TRAIN/'source_index.json')['files'] if e['rfilename'].startswith('data/val/') and e['rfilename'].endswith('.parquet')]
    assert len(val)==24
    for entry in val:
        p=(ix.TRAIN/entry['rfilename']).resolve()
        assert p.is_relative_to(ix.TRAIN/'data/val') and p.stat().st_size==entry['size'] and digest(p)==entry['lfs']['sha256']
        for j,i in enumerate(pq.read_table(p,columns=['uuid'],use_threads=False).column(0).to_pylist()):
            assert i not in locations
            locations[i]=dict(id=i,row=j,shard=entry['rfilename'])
    eligible=sorted(set(locations)-set.union(*groups.values()))
    assert len(locations)==9734 and len(eligible)==8994
    draw=random.Random(SEED).sample(eligible,DRAW)
    assert not any(set(draw)&g for g in groups.values())
    batch=[locations[i] for i in draw]
    pin(OUT/'draw.json',dict(rows=batch,protocol=digest(OUT/'protocol.json')))
    state('assets')
    rows=sa.materialize(batch,ASSETS/'private')
    assert [q['id'] for q in rows]==draw
    state('step')
    check=sa.probe_references(rows,workers=5)
    retry=[r for r in rows if check[r['id']]['status']=='probe_error']
    if retry:check.update(sa.probe_references(retry,workers=1))
    assert all(v['status']!='probe_error' for v in check.values())
    state('pixel_check')
    prior={ix.query(r)[1] for r in past}
    for r in former:
        i=r['id']
        p=Path('/data/lzh/cache/cad_evoopt_v1/confirm512')/i[:2]/i
        files=sorted(p.glob('*.png'))
        assert len(files)==8
        prior.add(ix.query(dict(images=files))[1])
    count=0
    for part in read(ix.ROOT/'index.json'):
        p=ix.path(part['shard'])
        assert digest(p)==part['sha']
        with np.load(p,allow_pickle=False) as q:
            count+=len(q['keys'])
            prior.update(q['keys'].tolist())
    assert count==len(groups['pool'])
    state('shape_check')
    train=read(TRAIN64/'dataset.json')
    assert digest(CACHE/'fields.npy')==train['hashes']['fields']
    prev=read(RUN/'no_retrieval/material32_v2/protocol.json')
    split=RUN/'iteration2/learned_material_v2/split.json'
    assert digest(split)==prev['split']
    oldpath=CACHE.parent.parent/'material_grid_v2.npy'
    assert digest(oldpath)==prev['grids']
    s=read(split)
    small=np.load(oldpath,allow_pickle=False,mmap_mode='r')
    big=np.load(CACHE/'fields.npy',allow_pickle=False,mmap_mode='r')
    bank=[coarse(small[j]) for j in s['train']+s['check']]
    bank.extend(coarse(t) for t in big if t.any())
    keys=np.stack(list(map(signature,bank)))
    prior_grids=len(bank)
    assert near(bank[1].transpose(2,0,1)[::-1],bank,keys)
    byfile=defaultdict(list)
    for p in batch:byfile[p['shard']].append(p)
    blobs={}
    for name,parts in byfile.items():
        a=pq.read_table(ix.TRAIN/name,columns=['uuid','stl_file'],use_threads=False)
        for p in parts:
            assert a.column(0)[p['row']].as_py()==p['id']
            blobs[p['id']]=a.column(1)[p['row']].as_py()
    def describe(q):
        i=q['id']
        v=check[i]
        assert v['step_sha256']==q['step_sha256']==digest(Path(q['step_path']))
        if v['status']!='valid':return ('invalid_step',None,None)
        rgb=ix.query(q)[1]
        if rgb in prior:return ('duplicate_rgb',None,None)
        y=label(blobs[i],image(q)[1])
        if y is None:return ('mesh_check_unverified',None,None)
        x=coarse(y[0])
        if near(x,bank,keys):return ('close_to_auxiliary',None,None)
        return ('ok',rgb,x)
    used=set()
    seen=[]
    accepted=[]
    excluded=Counter()
    with ThreadPoolExecutor(6) as ex:
        for q,(status,rgb,x) in zip(rows,ex.map(describe,rows)):
            if status!='ok':excluded[status]+=1
            elif rgb in used:excluded['rgb_within_draw']+=1
            elif seen and near(x,seen,np.stack(list(map(signature,seen)))):excluded['shape_within_draw']+=1
            else:
                used.add(rgb)
                seen.append(x)
                accepted.append((q,rgb))
    assert len(accepted)+sum(excluded.values())==DRAW and len(accepted)>=N
    selected=accepted[:N]
    origins={q['id'] for q,_ in selected}
    assert len(origins)==N and not any(origins&g for g in groups.values())
    images=[]
    refs=[]
    hashes={}
    for q,rgb in selected:
        k=hashlib.sha256(('fresh-v1-'+rgb).encode()).hexdigest()[:24]
        paths=[]
        for j,f in enumerate(q['images']):
            dest=ASSETS/'inputs'/k/(k+'_'+str(j)+'.png')
            write(dest,Path(f).read_bytes(),immutable=True)
            paths.append(str(dest))
        rec=dict(id=k,images=paths)
        assert ix.query(rec)[1]==rgb
        images.append(rec)
        hashes[k]=[digest(Path(p)) for p in paths]
        refs.append(dict(id=k,step_path=q['step_path'],step_sha256=q['step_sha256']))
    assert len(hashes)==N
    write(OUT/'images.jsonl',sa.jsonlines(images),immutable=True)
    write(OUT/'refs.jsonl',sa.jsonlines(refs),immutable=True)
    pin(OUT/'view_hashes.json',hashes)
    pin(OUT/'report.json',dict(status='passed',n=N,seed=SEED,total=len(locations),eligible=len(eligible),
        excluded_by_id={k:len(g&set(locations)) for k,g in groups.items()},draw=DRAW,rejected=dict(excluded),
        usable=len(accepted),overlaps={k:len(origins&g) for k,g in groups.items()},original_ids_hash=idhash(origins),
        previous_rgb_count=len(prior),aux_grids=prior_grids,validation_retries=len(retry),protocol=digest(OUT/'protocol.json'),
        images=digest(OUT/'images.jsonl'),refs=digest(OUT/'refs.jsonl'),view_hashes=digest(OUT/'view_hashes.json'),
        screen='Coarse shape and exact pixel safeguards do not prove disjoint CAD design families.'))
    state('ready')


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'split.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():generate()

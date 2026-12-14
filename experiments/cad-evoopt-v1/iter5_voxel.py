"""Calibrate a cheap mesh-based label on disjoint training pairs against the frozen STEP scorer."""
import base64
import fcntl
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from numba import njit

from bench_manifest import RUN, SIM, digest, lines, read, publish
from iter2_index import PARENT, TRAIN
from iter2_retrieval import POOL, CACHE
from iter2_joint import pin, NORM, BASE
from iter3_fill_train import TRI, AUX, OUT as FILL

OUT=RUN/'iteration2/voxel_train_check'
GATE=dict(pairs=120,mae=.06,correlation=.90,ordered=.90,margin=.1)


def state(phase):
    publish(OUT/'state.json',dict(pid=os.getpid(),phase=phase,at=time.time(),
           start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def population():
    evidence=read(SIM/'split_audit.json')
    assert evidence['status']=='passed' and not any(evidence['intersections'].values())
    assert digest(PARENT)==evidence['pool_candidates_sha256']
    assert digest(POOL)==read(SIM/'retrieval/reference_pool_audit.json')['pool20k_sha256']
    items=lines(POOL)
    valid={q['id'] for q in lines(PARENT)}
    assert len(items)==len({q['id'] for q in items})==20000
    assert all(q['id'] in valid and q['reference_status']=='valid' for q in items)
    assert digest(AUX/'labels.npy')==read(FILL/'report.json')['labels']
    y=np.load(AUX/'labels.npy',allow_pickle=False)
    good=np.flatnonzero((y>0)&(y<1.0001))
    ids=np.random.default_rng(42).permutation(good)
    assert len(ids)==19996
    return items,ids[2000:],ids[:2000]


def meshes(items,indices):
    ids={items[i]['id']:int(i) for i in indices}
    groups=defaultdict(list)
    for row in lines(PARENT):
        if row['id'] in ids:groups[row['shard']].append(row)
    def load(pair):
        shard,rows=pair
        path=(TRAIN/shard).resolve()
        assert path.is_relative_to(TRAIN/'data/train')
        table=pq.read_table(path,columns=['uuid','stl_file'],use_threads=False)
        for q in rows:
            j=q['row']
            assert table.column(0)[j].as_py()==q['id']
            yield ids[q['id']],table.column(1)[j].as_py()
    def one(t):return list(load(t))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for block in pool.map(one,groups.items()):yield from block


@njit(nogil=True)
def raster(p,n):
    # Signed-independent parity along z. Shift x and y rays off triangulation seams.
    v=np.zeros((n,n,n),np.uint8)
    for t in p:
        a,b,c=t[0],t[1],t[2]
        dx,dy=b[0]-a[0],b[1]-a[1]
        ex,ey=c[0]-a[0],c[1]-a[1]
        det=dx*ey-dy*ex
        if abs(det)<1.e-12:continue
        for i in range(max(0,int(min(a[0],b[0],c[0]))),min(n,int(max(a[0],b[0],c[0]))+1)):
            for j in range(max(0,int(min(a[1],b[1],c[1]))),min(n,int(max(a[1],b[1],c[1]))+1)):
                x=i+.50001231-a[0]
                y=j+.49997139-a[1]
                u=(x*ey-y*ex)/det
                w=(dx*y-dy*x)/det
                if u>=0 and w>=0 and u+w<=1:
                    z=a[2]+u*(b[2]-a[2])+w*(c[2]-a[2])
                    k=max(0,int(np.ceil(z-.5)))
                    if k<n:v[i,j,k]^=1
    for i in range(n):
        for j in range(n):
            for k in range(1,n):v[i,j,k]^=v[i,j,k-1]
    return v


def occupancy(blob,n=72):
    assert 84<len(blob)==84+50*int.from_bytes(blob[80:84],'little')
    v=np.frombuffer(blob,dtype=TRI,offset=84)['points'].astype('float64')
    lo=v.min((0,1)); hi=v.max((0,1))
    v=(v-(lo+hi)/2)/(hi-lo).max()
    a,b,c=v.transpose(1,0,2)
    w=np.einsum('ij,ij->i',a,np.cross(b,c))
    assert abs(w.sum())>1.e-12
    w=w/w.sum()
    total=v.sum(1)
    center=w@total/4
    moments=np.concatenate((v,total[:,None]),axis=1)
    cov=np.einsum('t,tki,tkj->ij',w,moments,moments)/20-np.outer(center,center)
    scale=np.sqrt(2*np.trace(cov))
    assert np.isfinite(scale) and scale>0
    p=(v-center)/scale
    axes=np.linalg.eigh(cov)[1][:,::-1]
    b0=raster(v*(n*.97)+n/2,n)
    aligned=raster(p*(n/2.8)+n/2,n)
    canonical=raster((p@axes)*(n/2.8)+n/2,n)
    return np.stack([np.packbits(q) for q in [b0,aligned,canonical,canonical[:,::-1,::-1],
                                             canonical[::-1,:,::-1],canonical[::-1,::-1,:]]])


def compare(x,y):
    y=y[[0,1,2,2,2,2]]
    overlap=np.bitwise_count(x&y).sum(1)
    union=np.bitwise_count(x|y).sum(1)
    return overlap/np.maximum(union,1)


def sanity():
    corners=np.array([[i,j,k] for i in (0,1) for j in (0,1) for k in (0,1)],float)
    faces=np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]])
    box=corners[faces]
    a=raster(box*16+8,32)
    b=raster(box*16+np.array([16.,8.,8.]),32)
    assert a.sum()==b.sum()==16**3 and (a&b).sum()==8*16**2
    tri=np.zeros(12,dtype=TRI)
    def encode(p):
        tri['points']=p
        return bytes(80)+(12).to_bytes(4,'little')+tri.tobytes()
    x=occupancy(encode(box),32)
    assert compare(x,occupancy(encode(2*box+6),32)).min()==1.


def pilot_jobs(train):
    arrays=[np.load(CACHE/(str(j)+'.npy'),allow_pickle=False) for j in range(0,20000,400)]
    x=np.concatenate(arrays)
    pool=train[40:]
    jobs=[]
    total=np.zeros((40,len(pool)),np.float32)
    for channel,w in enumerate((.55,.30,.15)):
        a=x[train[:40],channel].astype('float32')
        b=x[pool,channel].astype('float32')
        dot=a@b.T
        total+=w*dot/((a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-dot+1.e-6)
    for i,s in zip(train[:40],total):
        used=set()
        for j in pool[np.argsort(-s,kind='stable')]:
            key=x[j].tobytes()
            if key==x[i].tobytes() or key in used:continue
            used.add(key)
            jobs.append((int(i),int(j)))
            if len(used)==3:break
    return jobs


def run():
    state('sanity')
    sanity()
    items,train,held=population()
    from score_stage import p1
    fp=''.join(digest(p1.LEGACY/q) for q in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==read(BASE/'metrics/C.json')['scoring_implementation']
    jobs=pilot_jobs(train)
    assert len(jobs)==120 and not set(held).intersection(i for job in jobs for i in job)
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),source=digest(POOL),seed=42,gate=GATE,jobs=jobs,
         scope='geometric labels for training retrieval ranker only; never used for reported CAD scores',scorer=fp))
    state('mesh')
    vox={i:occupancy(raw) for i,raw in meshes(items,set(x for job in jobs for x in job))}
    pred=np.stack([compare(vox[j],vox[i]) for i,j in jobs])
    pin(OUT/'surrogate.json',pred.tolist())
    state('occt')
    def step(i):
        p=Path(items[i]['step_path'])
        assert p.resolve().is_relative_to(Path('/data/lzh')) and 'holdout' not in p.parts
        assert digest(p)==items[i]['step_sha256']
        return base64.b64encode(p.read_bytes()).decode()
    def one(job):
        i,j=job
        dest=OUT/'scores'/f'{i}_{j}.json'
        if not dest.exists():
            r=p1.bridge.sandbox_run(dict(prediction_b64=step(j),truth_b64=step(i)),timeout=600)
            assert 0<=r[NORM]<=1.000001
            pin(dest,{k:r[k] for k in [NORM,'iou_scale_aligned','iou_translation_aligned','iou_raw']})
        return read(dest)[NORM]
    with ThreadPoolExecutor(max_workers=8) as pool:
        labels=np.array(list(pool.map(one,jobs)))
    def stats(x):
        diff=lambda y:(y.reshape(-1,3)[:,[0,0,1]]-y.reshape(-1,3)[:,[1,2,2]])
        mask=abs(diff(labels))>=GATE['margin']
        picks=x.reshape(-1,3).argmax(1)
        exact=labels.reshape(-1,3)
        return dict(mae=float(abs(x-labels).mean()),correlation=float(np.corrcoef(x,labels)[0,1]),
            ordered=float((diff(x)[mask]*diff(labels)[mask]>0).mean()),meaningful_pairs=int(mask.sum()),
            top1=float(exact[np.arange(40),picks].mean()))
    final=stats(pred.max(1))
    passed=all([final['mae']<=GATE['mae'],final['correlation']>=GATE['correlation'],
                final['ordered']>=GATE['ordered'],final['meaningful_pairs']>=20])
    publish(OUT/'report.json',dict(n=120,queries=40,grid=72,full=final,bbox=stats(pred[:,0]),scale=stats(pred[:,1]),
           first=float(labels[::3].mean()),oracle=float(labels.reshape(-1,3).max(1).mean()),passed=passed,
           gate=GATE,protocol=digest(OUT/'protocol.json'),surrogate=digest(OUT/'surrogate.json')))
    state('completed')


if __name__=='__main__':
    os.umask(0o077)
    os.nice(10)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:run()
            except Exception:
                state('attention_required')
                raise

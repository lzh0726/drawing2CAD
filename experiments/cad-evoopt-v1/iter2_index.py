"""Image-only train index: verified membership, exact RGB deduplication, no target labels."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import cv2
import numpy as np
import pyarrow.parquet as pq

from bench_manifest import SIM, RUN, MAN, digest, lines, publish, read, write
from iter2_joint import pin

ROOT=RUN/'iteration2/library'
TRAIN=Path('/data/lzh/datasets/zero_to_cad')
CACHE=Path('/data/lzh/cache/cad_evoopt_v1/rgb_train_v1')
PARENT=SIM/'pool_candidates.jsonl'
cv2.setNumThreads(1)


def source():
    audit=read(SIM/'split_audit.json')
    assert audit['status']=='passed' and not any(audit['intersections'].values())
    assert digest(PARENT)==audit['pool_candidates_sha256']
    rows=lines(PARENT)
    assert len(rows)==len({x['id'] for x in rows})==audit['counts']['pool']
    assert not {r['id'] for r in rows}.intersection(x['id'] for x in lines(MAN/'image_dev.jsonl'))
    groups=defaultdict(list)
    for r in rows:
        assert (TRAIN/r['shard']).resolve().is_relative_to(TRAIN/'data/train')
        groups[r['shard']].append(r)
    return groups


def describe(imgs):
    h=hashlib.sha256()
    views=[]
    assert len(imgs)==8
    for x in imgs:
        assert x.shape==(256,256,3) and x.dtype==np.uint8
        h.update(np.ascontiguousarray(x))
        gray=cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)
        views.append(np.stack([cv2.resize(m,(32,32),interpolation=cv2.INTER_AREA) for m in (
            cv2.inRange(x,(0,0,0),(232,232,232)),255-gray,cv2.Canny(gray,40,100))]))
    return np.stack(views,axis=1).reshape(3,-1),h.hexdigest()


def query(item):
    return describe([cv2.imread(str(p),cv2.IMREAD_COLOR) for p in item['images']])


def path(shard):
    return CACHE/(Path(shard).stem+'.npz')


def index(shard_rows):
    shard,rows=shard_rows
    p=path(shard)
    ids={r['row']:r['id'] for r in rows}
    assert len(ids)==len(rows)
    if not p.exists():
        out=[];offset=0
        names=['image_'+str(i) for i in range(8)]
        for batch in pq.ParquetFile(TRAIN/shard).iter_batches(batch_size=32,columns=['uuid']+names,use_threads=False):
            for j,raw in enumerate(batch.to_pylist(),offset):
                if j not in ids:continue
                assert raw['uuid']==ids[j]
                feat,h=describe([cv2.imdecode(np.frombuffer(raw[n],dtype='uint8'),cv2.IMREAD_COLOR) for n in names])
                out.append((ids[j],feat,h))
            offset+=batch.num_rows
        assert len(out)==len(rows)
        with p.with_suffix('.tmp').open('wb') as f:
            np.savez(f,ids=[v[0] for v in out],desc=np.stack([v[1] for v in out]),keys=[v[2] for v in out])
        p.with_suffix('.tmp').replace(p)
    with np.load(p,allow_pickle=False) as cache:
        assert list(cache['ids'])==[ids[k] for k in sorted(ids)]
    return dict(shard=shard,n=len(ids),sha=digest(p))


def main():
    g=source()
    pin(ROOT/'protocol.json',dict(script=digest(Path(__file__)),source=digest(PARENT),
        status='provisional image candidates only; check STEP before admission',
        selection='exclude bit-identical ordered eight-view RGB, shortlist by 55/30/15 overlap'))
    results=[]
    with ThreadPoolExecutor(max_workers=12) as ex:
        for entry in ex.map(index,sorted(g.items())):
            results.append(entry)
            publish(ROOT/'progress.json',dict(pid=os.getpid(),shards=len(results),total=len(g),n=sum(t['n'] for t in results)))
    pin(ROOT/'index.json',results)


if __name__=='__main__':
    os.umask(0o077)
    ROOT.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    with (ROOT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()

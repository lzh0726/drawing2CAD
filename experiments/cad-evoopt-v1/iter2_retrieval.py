"""Check if a disjoint training-shape library contains useful views before fitting any code."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import json
import cv2
import numpy as np
from bench_manifest import RUN, SIM, MAN, digest, lines, read, publish, write
from vista_judge import rgb

ROOT=RUN/'iteration2/nearest'
POOL=SIM/'retrieval/pool20k.jsonl'
CACHE=Path('/data/lzh/cache/cad_evoopt_v1/registered_20k')
cv2.setNumThreads(1)
SIDE=32


def features(row):
    imgs=[]
    for i,name in enumerate(row['images']):
        path=Path(name).resolve()
        assert path.is_relative_to(Path('/data/lzh')) and 'holdout' not in path.parts
        img=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
        assert img.shape[:2]==(256,256)
        if img.shape!=(256,256,3):
            img=np.asarray(rgb(path))[:,:,::-1]
        gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        mask=(cv2.inRange(img,(0,0,0),(232,232,232)))
        edge=cv2.Canny(gray,40,100)
        # Preserve camera order, common scale and offsets. Never use target 3D data.
        imgs.append(np.stack([cv2.resize(x,(SIDE,SIDE),interpolation=cv2.INTER_AREA)
                              for x in (mask,255-gray,edge)]))
    assert len(imgs)==8
    return np.stack(imgs,axis=1).reshape(3,-1)


def search(queries,items):
    x=np.stack([features(r) for r in queries]).astype(np.float32)
    scores=np.zeros((len(x),len(items)),np.float32)
    silhouette=np.zeros_like(scores)
    for start in range(0,len(items),400):
        batch=items[start:start+400]
        data=CACHE/(str(start)+'.npy')
        if not data.exists():
            with ThreadPoolExecutor(max_workers=10) as pool:
                part=np.stack(list(pool.map(features,batch)))
            with data.with_suffix('.tmp').open('wb') as out:
                np.save(out,part,allow_pickle=False)
            data.with_suffix('.tmp').replace(data)
        y=np.load(data,allow_pickle=False).astype(np.float32)
        assert y.shape==(len(batch),3,8*SIDE**2)
        dest=slice(start,start+len(batch))
        for i,weight in enumerate((.55,.30,.15)):
            a,b=x[:,i,:],y[:,i,:]
            dot=a@b.T
            sim=dot/(np.square(a).sum(1)[:,None]+np.square(b).sum(1)-dot+1e-6)
            scores[:,dest]+=weight*sim
            if not i:
                silhouette[:,dest]=sim
        publish(ROOT/'progress.json',dict(processed=start+len(batch),n=len(items),pid=os.getpid()))
    rows=[]
    for r,s,m in zip(queries,scores,silhouette):
        order=np.argsort(-s,kind='stable')[:8]
        rows.append(dict(id=r['id'],nearest=[dict(id=items[k]['id'],score=float(s[k]),sil=float(m[k])) for k in order],
                         best_sil=float(m.max())))
    return rows


def main():
    audit=read(SIM/'split_audit.json')
    valid=read(SIM/'retrieval/reference_pool_audit.json')
    assert audit['status']==valid['status']=='passed' and not any(audit['intersections'].values())
    assert digest(POOL)==valid['pool20k_sha256'] and digest(SIM/'pool_candidates.jsonl')==audit['pool_candidates_sha256']==valid['parent_pool_sha256']
    items=lines(POOL)
    candidates={r['id'] for r in lines(SIM/'pool_candidates.jsonl')}
    assert len(items)==len({v['id'] for v in items})==20000
    assert all(v['id'] in candidates and v['reference_status']=='valid' for v in items)
    queries=lines(MAN/'image_dev.jsonl')
    assert len(queries)==60 and not candidates.intersection(r['id'] for r in queries)
    signature=dict(pool=digest(POOL),script=digest(Path(__file__)),manifest=digest(MAN/'image_dev.jsonl'),
                   hypothesis='Frequent high-similarity neighbors may justify template fitting',
                   criterion='At least 15/60 with top-ranked joint score >= 0.80 before considering a broad transfer trial')
    write(CACHE/'protocol.json',json.dumps(signature,sort_keys=True).encode(),immutable=True)
    result=search(queries,items)
    summary={}
    for k,a in [('score',[r['nearest'][0]['score'] for r in result]),('sil',[r['best_sil'] for r in result])]:
        summary[k]=dict(mean=float(np.mean(a)),median=float(np.median(a)),
                        ge080=sum(v>=.8 for v in a),ge090=sum(v>=.9 for v in a),ge095=sum(v>=.95 for v in a))
    publish(ROOT/'report.json',dict(protocol=signature,summary=summary,pass_for_broad_fit=summary['score']['ge080']>=15,cases=result))


if __name__=='__main__':
    os.umask(0o077)
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()

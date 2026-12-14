"""Rerank only a locked dev candidate set using dark curve distances in registered coordinates."""
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

import cv2
import numpy as np
from bench_manifest import MAN, RUN, lines, read, digest, write, publish
from iter2_rank import target, mask, OUT as FEATURES, K6, BASE
from vista_judge import rgb

OUT=RUN/'iteration2/wire'
cv2.setNumThreads(1)


def maps(src):
    x=np.asarray(rgb(src))
    m=mask(src)
    black=(x.max(2)<32).astype('uint8')
    outline=m-cv2.erode(m,np.ones((3,3),np.uint8))
    return (black | outline).astype(bool),m


def distance(points):
    return cv2.distanceTransform((~points).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)


@lru_cache(maxsize=12)
def reference(paths):
    gt,_=target(paths)
    ts=[]
    for p in paths:
        edges,_=maps(p)
        ts.append((edges,distance(edges)))
    return gt,ts


def wire_score(views,images,boxes):
    gt,ts=reference(tuple(views))
    b=np.asarray(boxes)
    px=gt[:,2:].max()/b[:,2:].max()
    scores=[]
    for bm,img,(truth,dt) in zip(b,images,ts):
        e,m=maps(img)
        x,y,w,h=cv2.boundingRect(m)
        sx,sy=px*bm[2:]/[w,h]
        dx,dy=127.5+px*bm[:2]-[sx*(x+(w-1)/2),sy*(y+(h-1)/2)]
        p=cv2.warpAffine(e.astype('float32'),np.array([[sx,0,dx],[0,sy,dy]]),(256,256))>.17
        if not p.any() or not truth.any():
            scores.append(0.)
            continue
        diff=distance(p)
        # Soft two-scale Chamfer affinity, robust to subpixel edge width and outliers.
        def affinity(d):
            return float(np.mean(.5*np.exp(-d/3.)+.5*np.exp(-d/12.)))
        scores.append((affinity(dt[p])+affinity(diff[truth]))/2)
    return float(np.mean(scores))


def rank(img):
    sid=img['id']
    sealed=read(K6/'sealed'/(sid+'.json'))
    pool=[]
    for k,h in enumerate(sealed['hashes']):
        path=BASE/'A'/sid/f'a{k}.json'
        assert digest(path)==h
        v=read(path)
        if not v['valid_single']:continue
        feat=read(FEATURES/'features'/sid/(h+'.json'))
        assert feat['key']==h
        score=wire_score(img['images'],v['rendered'],feat['boxes'])
        pool.append(dict(key=h,k=k,wire=score,J=feat['j'],sil=feat['sil'],tie=feat['tie']))
    short=[r for r in pool if r['sil']>=max(v['sil'] for v in pool)-.025]
    def pick(w,items):
        return min(items,key=lambda v:(-((1-w)*v['J']+w*v['wire']),v['tie']))['key']
    return dict(v2=pick(0,short),wire25=pick(.25,short),wire25_unbounded=pick(.25,pool),
                wire_only=pick(1,pool),values=pool)


def main():
    protocol=dict(primary='wire25',weight=.25,gate=.005,criterion='same silhouette band as V2',
                  scope='exploratory same Dev60 six candidates; no val/test',implementation=digest(Path(__file__)),
                  center=digest(FEATURES/'report.json'),manifest=digest(MAN/'image_dev.jsonl'))
    write(OUT/'protocol.json',json.dumps(protocol,sort_keys=True).encode(),immutable=True)
    inputs=lines(MAN/'image_dev.jsonl')
    assert len(inputs)==60
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows={img['id']:result for img,result in zip(inputs,pool.map(rank,inputs))}
    write(OUT/'sealed.json',json.dumps(rows,sort_keys=True).encode(),immutable=True)
    scores={}
    indices=np.random.default_rng(42).integers(60,size=(10000,60))
    for method in ('v2','wire25','wire25_unbounded','wire_only'):
        a=np.array([read(K6/'occt'/sid/(d[method]+'.json'))['iou'] for sid,d in sorted(rows.items())])
        if method=='v2':
            assert abs(a.mean()-read(RUN/'stageA_metrics.json')['groups']['dev']['iou_paper_normalized'])<1e-9
            base=a
        delta=a-base
        scores[method]=dict(mean=float(a.mean()),gain=int(sum(delta>1e-6)),hurt=int(sum(delta< -1e-6)),
            ci95=np.quantile(delta[indices].mean(1),[.025,.975]).tolist(),delta=float(delta.mean()))
    publish(OUT/'report.json',dict(n=60,methods=scores,qualify=scores['wire25']['delta']>=.005))


if __name__=='__main__':
    os.umask(0o077)
    main()

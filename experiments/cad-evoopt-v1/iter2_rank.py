"""Precommitted 60-case center-aware ranking test on existing frozen A candidates."""
import fcntl
import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import center_probe as cp
from bench_manifest import RUN, MAN, digest, lines, publish, read, write
from evo_search import rank_key
from vista_judge import rgb

OUT=RUN/'iteration2/center_rank'
K6=RUN/'diagnostics/dev_k6'
BASE=RUN/'bench/base'
cv2.setNumThreads(1)


def mask(image):
    x=np.asarray(rgb(image),dtype=np.float32)
    bg=np.concatenate([v.reshape(-1,3) for v in (x[:3,:3],x[-3:,:3],x[:3,-3:],x[-3:,-3:])]).mean(0)
    return (np.sum((x-bg)**2,axis=2)>1600).astype(np.uint8)


@lru_cache(maxsize=64)
def target(paths):
    return cp.image_boxes(paths),[mask(p) for p in paths]


def registered(paths, renders, boxes):
    """One common scale, no independent shifts. Pixel coordinates denote pixel centers."""
    gt,refs=target(tuple(paths))
    b=np.array(boxes,float)
    px=gt[:,2:].max()/b[:,2:].max()
    scores=[]
    for bm,img,ref in zip(b,renders,refs):
        m=mask(img)
        x,y,w,h=cv2.boundingRect(m)
        if min(w,h)==0: raise ValueError('Empty projection')
        sx,sy=px*bm[2:]/[w,h]
        dx,dy=127.5+px*bm[:2]-[sx*(x+(w-1)/2),sy*(y+(h-1)/2)]
        projected=cv2.warpAffine(m,np.array([[sx,0,dx],[0,sy,dy]]),(256,256),flags=cv2.INTER_NEAREST)
        scores.append(np.count_nonzero(projected&ref)/np.count_nonzero(projected|ref))
    return dict(reg=float(np.mean(scores)),center=cp.center_error(gt,b),
                offset=float(np.max(abs(gt[:,:2]))))


def protocol():
    r=read(cp.OUT/'report.json')
    assert r['all']['n']==48 and r['all']['bbox_mae']<1.0 and r['all']['all_centers_within_2px']>=44
    assert r['probe_sha256']==digest(Path(cp.__file__))
    assert r['worker_sha256']==digest(cp.OUT/'sandbox/cad_worker_a6000.py')
    return dict(cohort='dev60',primary='0.65*J + 0.35*registered silhouette, same 0.025 band',
                exploratory=['center penalty','full pool','registered alone'],seed=42,
                calibration=digest(cp.OUT/'report.json'),frozen=digest(BASE/'A/sealed.json'),
                manifest=digest(MAN/'image_dev.jsonl'),script=digest(Path(__file__)),
                rule='investigate for confirmation if primary delta >= 0.005; never tune on val or test')


def features(img,k,bridge):
    sid=img['id']
    src=BASE/'A'/sid/('a%d.json'%k)
    key=digest(src)
    assert key==read(K6/'sealed'/(sid+'.json'))['hashes'][k]
    path=OUT/'features'/sid/(key+'.json')
    if path.exists():return read(path)
    row=read(src)
    if not row['valid_single']: return None
    y=bridge.sandbox_run(dict(exec_render=True,code=row['code'],audit_projection=True,cand_timeout=110),timeout=145)
    if not y.get('ok') or not y['report']['valid_single']:raise ValueError('Projection replay failed')
    boxes=y['report']['boxes']
    # Use precisely the original render so that only the registration changes.
    z=registered(img['images'],row['rendered'],boxes)
    res=dict(k=k,key=key,j=row['judge_score'],sil=row['sil'],tie=rank_key(row)[1],boxes=boxes,**z)
    publish(path,res)
    return res


def decisions(rows):
    inside=[r for r in rows if r['sil']>=max(p['sil'] for p in rows)-.025]
    def best(pool,fun):
        return min(pool,key=lambda r:(-fun(r),r['tie']))['k']
    def fused(r):
        return .65*r['j']+.35*r['reg']
    return dict(v2=best(inside,lambda r:r['j']),primary=best(inside,fused),
                no_band=best(rows,fused),reg_only=best(rows,lambda r:r['reg']),
                shift_only=best(inside,lambda r:r['j']-r['center']/128))


def evaluate():
    choices=read(OUT/'sealed.json')
    assert len(choices)==60
    refs={r['id']:r['step_sha256'] for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    scorer=read(RUN/'stageC_metrics.json')['scoring_implementation']
    assert set(refs)==set(choices)
    rows=[]
    for sid,r in sorted(choices.items()):
        seal=read(K6/'sealed'/(sid+'.json'))
        assert r['picks']['v2']==seal['choice']['v2']
        def score(k):
            s=read(K6/'occt'/sid/(seal['hashes'][k]+'.json'))
            assert s['ref']==refs[sid] and s['scorer']==scorer and s['valid_single']
            return s['iou']
        rows.append(dict(offset=r['offset'],**{tag:score(k) for tag,k in r['picks'].items()}))
    reports={}
    for group,pop in [('all',rows),('offset_ge_4px',[r for r in rows if r['offset']>=4])]:
        baseline=np.array([r['v2'] for r in pop])
        idx=np.random.default_rng(42).integers(len(pop),size=(10000,len(pop)))
        out={}
        for method in rows[0].keys()-{'offset'}:
            new=np.array([r[method] for r in pop])
            d=new-baseline
            out[method]=dict(norm=float(new.mean()),delta=float(d.mean()),gain=int(sum(d>1e-6)),
                             hurt=int(sum(d< -1e-6)),ci95=np.quantile(d[idx].mean(1),[.025,.975]).tolist())
        reports[group]=dict(n=len(pop),methods=out)
    assert abs(reports['all']['methods']['v2']['norm']-read(RUN/'stageA_metrics.json')['groups']['dev']['iou_paper_normalized'])<1e-9
    publish(OUT/'report.json',dict(seal=digest(OUT/'sealed.json'),protocol=digest(OUT/'protocol.json'),
                                   qualify=reports['all']['methods']['primary']['delta']>=.005,groups=reports))


def main():
    rows=lines(MAN/'image_dev.jsonl')
    assert len(rows)==60
    bridge=cp.sandbox()
    write(OUT/'protocol.json',json.dumps(protocol(),sort_keys=True).encode(),immutable=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        pairs=[(row,k) for row in rows for k in range(6)]
        vals=list(pool.map(lambda t:features(*t,bridge),pairs))
    groups={}
    for i,img in enumerate(rows):
        candidates=[x for x in vals[i*6:i*6+6] if x is not None]
        groups[img['id']]=dict(picks=decisions(candidates),offset=candidates[0]['offset'])
    assert sum(v is not None for v in vals)==356
    write(OUT/'sealed.json',json.dumps(groups,sort_keys=True).encode(),immutable=True)
    evaluate()


if __name__=='__main__':
    os.umask(0o077)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()

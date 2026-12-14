"""Only the 3 existing train neighbors may be reranked. No change to benchmark programs."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import cv2
import numpy as np
import pyarrow.parquet as pq

from bench_manifest import RUN, MAN, SIM, digest, read, lines, publish
from iter2_index import PARENT, TRAIN, CACHE, describe
from iter2_bank import OUT as BANK
from iter2_joint import NORM, pin

D=BANK/'dev'
OUT=RUN/'iteration2/details'
cv2.setNumThreads(1)


def assets(items):
    assert digest(PARENT)==read(SIM/'split_audit.json')['pool_candidates_sha256']
    train={r['id']:r for r in lines(PARENT)}
    groups=defaultdict(list)
    for sid in items:
        if not (CACHE/'ordered_rgb'/f'{sid}.npz').exists():
            groups[train[sid]['shard']].append(train[sid])
    def block(arg):
        shard,parts=arg
        f=(TRAIN/shard).resolve()
        assert f.is_relative_to(TRAIN/'data/train')
        cols=['image_'+str(i) for i in range(8)]
        table=pq.read_table(f,columns=['uuid']+cols,use_threads=False)
        for entry in parts:
            k,sid=entry['row'],entry['id']
            assert table.column('uuid')[k].as_py()==sid
            rgb=[cv2.imdecode(np.frombuffer(table.column(c)[k].as_py(),np.uint8),cv2.IMREAD_COLOR) for c in cols]
            assert describe(rgb)[1]==items[sid]
            gray=np.stack([cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) for x in rgb])
            dest=CACHE/'ordered_rgb'/f'{sid}.npz'
            dest.parent.mkdir(parents=True,exist_ok=True)
            temp=dest.with_suffix('.'+str(os.getpid())+'.tmp')
            with temp.open('wb') as f:np.savez_compressed(f,gray=gray,key=items[sid])
            temp.replace(dest)
        return len(parts)
    with ThreadPoolExecutor(max_workers=4) as pool:
        return sum(pool.map(block,groups.items()))


def signature(g):
    # Three discrete luminances on orthogonal flat faces. Preserve curved and dark edges separately.
    assert g.shape==(8,256,256)
    flat=[np.abs(g.astype('int16')-n)<=1 for n in (82,93,123)]
    paint=(g>16)&(g<235)
    edge=g<=16
    channels=np.stack(flat+[paint&~np.any(flat,axis=0),edge])
    widths=np.stack([cv2.distanceTransform(v.astype('uint8'),cv2.DIST_L2,5) for v in paint])
    # Histograms of edge-to-interior distances distinguish narrow facets from broad areas.
    hist=np.stack([np.histogram(w[m],bins=[0,1.5,2.5,4,6,9,13,19,27,39,55,90,200])[0] for w,m in zip(widths,paint)])
    local=channels.reshape(5,8,16,16,16,16).sum((3,5))
    return local,hist


def score(x,y):
    def dice(u,v):
        return (2*np.minimum(u,v).sum()+1.)/(u.sum()+v.sum()+1.)
    a,b=x[0],y[0]
    spatial=dice(a[:-1],b[:-1])
    area=dice(a[:-1].sum((2,3)),b[:-1].sum((2,3)))
    freq=dice(a[-1],b[-1])
    width=dice(x[1],y[1])
    return dict(area=area,spatial=spatial,ink=freq,width=width,
                detail=.40*spatial+.25*area+.20*width+.15*freq)


def top(img,peers):
    sid=img['id']
    b=read(D/'blind'/(sid+'.json'))
    assert b['id']==sid
    target=signature(np.stack([cv2.cvtColor(cv2.imread(n,cv2.IMREAD_COLOR),cv2.COLOR_BGR2GRAY) for n in img['images']]))
    vals={}
    for k,p in enumerate(peers):
        key='neighbor'+str(k)
        if not b['visual'][key]['ok']:continue
        with np.load(CACHE/'ordered_rgb'/(p['id']+'.npz'),allow_pickle=False) as db:
            assert str(db['key'])==p['key']
            vals[key]=score(target,signature(db['gray']))
        vals[key]['registered']=b['visual'][key]['value']
        vals[key]['mix']=.75*vals[key]['detail']+.25*vals[key]['registered']
    base=b['three']
    arms=dict(current=base)
    for k in ('mix','detail','width','spatial','area','ink','first'):
        if base.startswith('neighbor'):
            arms[k]=next(iter(vals)) if k=='first' else max(vals,key=lambda name:vals[name][k])
        else:arms[k]=base
    return dict(id=sid,arms=arms,signals=vals)


def summarize():
    roster=read(OUT/'sealed.json')
    metrics={x['id']:x for x in read(D/'paired.json')}
    assert len(metrics)==len(roster)==60
    indices=np.random.default_rng(42).integers(60,size=(10000,60))
    reports={}
    for k in ('current','mix','detail','width','spatial','area','ink','first'):
        vals=[]
        for row in roster:
            b=metrics[row['id']]
            assert row['arms']['current']==b['arm']
            vals.append(b['metrics'][row['arms'][k]][NORM])
        a=np.array(vals)
        if k=='current':
            old=a
            assert abs(float(old.mean())-read(D/'report.json')['methods']['three']['mean'][NORM])<1e-10
        d=a-old
        reports[k]=dict(norm=float(a.mean()),delta=float(d.mean()),gain=int((d>1e-6).sum()),hurt=int((d< -1e-6).sum()),
                        ci95=np.quantile(d[indices].mean(1),[.025,.975]).tolist())
    publish(OUT/'report.json',dict(n=60,seal=digest(OUT/'sealed.json'),methods=reports,advance=reports['mix']['delta']>=.01))


def main():
    assert digest(D/'sealed.json')==read(D/'report.json')['seal']
    cases=lines(MAN/'image_dev.jsonl')
    peers=read(D/'admitted.json')['neighbors']
    assert {q['id'] for q in cases}==set(peers) and len(cases)==60
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),manifest=digest(MAN/'image_dev.jsonl'),
        inputs=digest(D/'sealed.json'),train=digest(D/'admitted.json'),primary='mix',gate=.01,
        intent='only change which checked training program is used, not the decision to retrieve'))
    assets({q['id']:q['key'] for a in peers.values() for q in a})
    with ThreadPoolExecutor(max_workers=5) as pool:
        decisions=list(pool.map(lambda x:top(x,peers[x['id']]),cases))
    pin(OUT/'sealed.json',decisions)
    summarize()


if __name__=='__main__':
    os.umask(0o077)
    main()

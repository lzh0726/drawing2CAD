"""How much does re-rendering change image features when matching DIFFERENT training objects?"""
import os
import numpy as np
from bench_manifest import RUN, read, digest, publish
from iter2_joint import pin
from iter5_voxel import population, CACHE
from pathlib import Path
from iter6_rgb import INPUT, OUT as COLOR, load, align, registered, describe, color
from iter2_rank import cp
from iter5_rank import signals

OUT=RUN/'iteration2/render_neighbors'


def descriptors(synth,boxes,target,dims,cal):
    same=registered(synth,boxes,target)
    raw=describe(same)[0]
    tone=describe(color(same,cal))[0]
    geo=align(synth,boxes,cal['diagonal_median']/np.linalg.norm(dims))
    return dict(raw=raw,tone=tone,mixed=np.stack([raw[0],tone[1],raw[2]]),diagonal=describe(color(geo,cal))[0])


def run():
    items,train,held=population()
    table=read(INPUT/'sealed.json')
    assert len(table)==64 and all(q['ok'] for q in table)
    report=read(COLOR/'report.json')
    assert report['passed'] and report['calibration']==digest(COLOR/'calibration.json')
    cal=read(COLOR/'calibration.json')
    pin(OUT/'protocol.json',dict(sources=digest(INPUT/'sealed.json'),palette=report['calibration'],script=digest(Path(__file__)),
           test='32 render checks against top 3 visually close different training IDs, no query geometry',
           gate='mixed mean abs similarity change <=0.03; also compare normalized learned input error to raw'))
    omit={q['id'] for q in table}
    idx=np.array([i for i in train if items[i]['id'] not in omit],int)
    assert not set(held).intersection(idx)
    gallery=np.concatenate([np.load(CACHE/(str(j)+'.npy'),allow_pickle=False) for j in range(0,20000,400)])
    query=np.stack([describe(load(q)[0])[0] for q in table[32:]])
    z=np.zeros((len(query),len(idx)),np.float32)
    for k,w in enumerate((.55,.30,.15)):
        x=query[:,k].astype('float32')
        y=gallery[idx,k].astype('float32')
        dot=x@y.T
        z+=w*dot/(np.square(x).sum(1)[:,None]+np.square(y).sum(1)-dot+1.e-6)
    selections=[]
    for i,s in enumerate(z):
        peers=[]
        for j in idx[np.argsort(-s,kind='stable')]:
            if np.array_equal(query[i],gallery[j]):continue
            peers.append(int(j))
            if len(peers)==3:break
        selections.append(peers)
    pin(OUT/'comparison_ids.json',selections)
    queries=[]
    banks=[]
    for row,peers in zip(table[32:],selections):
        x,y,b,a,d=load(row)
        native=describe(x)[0]
        for j in peers:
            boxes=cp.image_boxes(items[j]['images'])
            probes=descriptors(y,b,boxes,d,cal)
            banks.append(dict(native=native,**probes))
            queries.append(gallery[j])
    assert len(queries)==96
    features={}
    for key in banks[0]:
        features[key]=signals(np.stack(queries),np.stack([r[key] for r in banks]))
    a,b=features['native']
    std=np.clip(a.std(0),.01,None)
    stats={}
    for k,(x,y) in features.items():
        d=y-b
        stats[k]=dict(abs_change=float(np.abs(d).mean()),mean=float(y.mean()),delta=float(d.mean()),
             p90_abs=float(np.quantile(abs(d),.90)),feature_mae=float((np.abs(a-x)/std).mean()))
    mixed=stats['mixed']
    passed=mixed['abs_change']<=.03 and mixed['feature_mae']<stats['raw']['feature_mae']
    publish(OUT/'report.json',dict(n=96,candidates=32,methods=stats,passed=passed,
             source=digest(OUT/'comparison_ids.json'),protocol=digest(OUT/'protocol.json')))


if __name__=='__main__':
    os.umask(0o077)
    if not (OUT/'report.json').is_file():run()

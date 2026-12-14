"""Test an image-predicted material fraction as a veto on severe volume mismatch."""
from pathlib import Path
import os
import numpy as np
from bench_manifest import RUN, MAN, lines, digest, read, publish
from iter2_joint import NORM, FIELDS, pin
from iter2_bank import OUT as BANK
import iter3_fill_train as fit

I=RUN/'iteration2'
D=BANK/'dev'
C=I/'fill_candidates'
OUT=I/'fill_vote'


def vote(visual,volumes,chosen,prediction):
    opts=[k for k,v in visual.items() if v['ok'] and volumes[k]['ok']]
    if chosen not in opts or abs(volumes[chosen]['fill']-prediction)<=.20:
        return chosen
    def value(k):
        return visual[k]['value']-.85*max(0.,abs(volumes[k]['fill']-prediction)-.12)
    best=max([k for k in opts if visual[k]['reg']>=visual[chosen]['reg']-.20],key=value)
    return best if value(best)>value(chosen)+.01 else chosen


def main():
    model=fit.AUX/'ridge.npz'
    gate=read(fit.OUT/'report.json')
    assert gate['advance'] and gate['model']==digest(model)
    seal=digest(D/'sealed.json')
    assert seal==read(D/'report.json')['seal']==read(C/'protocol.json')['seal']
    protocol=dict(predictor=digest(model),dev=seal,measurements=digest(C/'sealed.json'),images=digest(MAN/'image_dev.jsonl'),
                  script=digest(Path(__file__)),gate='gain >=.01; no single, raw or scale loss; no label-dependent choices')
    pin(OUT/'protocol.json',protocol)
    images=lines(MAN/'image_dev.jsonl')
    x=fit.feat(np.stack([fit.query(r)[0] for r in images]))
    with np.load(model,allow_pickle=False) as f:
        pred=fit.predict(x,f)
    lookup={r['id']:r['sha'] for r in read(D/'sealed.json')}
    volumes=read(C/'sealed.json')
    assert len(images)==len(lookup)==len(volumes)==60
    results={}
    for img,y in zip(images,pred):
        sid=img['id']
        p=D/'blind'/(sid+'.json')
        assert digest(p)==lookup[sid]
        r=read(p)
        assert all(volumes[sid][k]['sha']==v['sha'] for k,v in r['visual'].items())
        results[sid]=dict(estimate=float(y),before=r['three'],after=vote(r['visual'],volumes[sid],r['three'],y))
    pin(OUT/'sealed.json',results)
    paired=read(D/'paired.json')
    assert len(paired)==60 and all(results[v['id']]['before']==v['arm'] for v in paired)
    boot=np.random.default_rng(42).integers(60,size=(10000,60))
    metrics={}
    for key in FIELDS:
        a,b=[np.array([v['metrics'][results[v['id']][m]][key] for v in paired],float) for m in ('before','after')]
        d=b-a
        metrics[key]=dict(before=float(a.mean()),after=float(b.mean()),delta=float(d.mean()),
           gain=int(sum(d>1e-6)),hurt=int(sum(d< -1e-6)),ci95=np.quantile(d[boot].mean(1),[.025,.975]).tolist())
    passed=metrics[NORM]['delta']>=.01 and all(metrics[k]['delta']>=0 for k in ('iou_scale_aligned','iou_raw','valid_single'))
    publish(OUT/'report.json',dict(n=60,changes=sum(r['before']!=r['after'] for r in results.values()),
                  seal=digest(OUT/'sealed.json'),metrics=metrics,advance=passed))


if __name__=='__main__':
    os.umask(0o077)
    main()

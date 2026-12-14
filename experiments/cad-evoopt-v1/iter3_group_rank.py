"""Exploratory query-grouped cross-validation on Dev60. No fitting or selection on Val/test."""
import os
from pathlib import Path
import numpy as np

from bench_manifest import RUN, MAN, digest, read, lines, publish
from iter2_bank import OUT as BANK
from iter2_joint import NORM, pin

I=RUN/'iteration2'
OUT=I/'group_rank'
D=BANK/'dev'


def rows():
    meta=read(D/'admitted.json')['neighbors']
    details={r['id']:r['signals'] for r in read(I/'details/sealed.json')}
    fill=read(I/'fill_vote/sealed.json')
    volume=read(I/'fill_candidates/sealed.json')
    assert len(set(meta))==len(set(details))==60
    dev={r['id'] for r in lines(MAN/'image_dev.jsonl')}
    assert dev==set(meta)==set(fill)==set(volume)
    train_ids=[a['id'] for v in meta.values() for a in v]
    assert len(set(train_ids))==len(train_ids) and not dev.intersection(train_ids)
    xx={}
    arms={}
    for sid in sorted(meta):
        row=read(D/'blind'/(sid+'.json'))
        old=row['three'];arms[sid]=old
        vals={}
        for j,near in enumerate(meta[sid]):
            k='neighbor'+str(j)
            v=row['visual'][k]
            if not v['ok']:continue
            q=details[sid][k]
            y=volume[sid][k]
            assert y['ok'] and v['sha']==y['sha']
            err=abs(y['fill']-fill[sid]['estimate'])
            vals[k]=[near['sim'],v['reg'],v['wire'],q['spatial'],q['area'],q['width'],q['ink'],
                     -err,-err**2,-abs(near['sim']-v['value']),-abs(q['area']-v['reg']),
                     -abs(q['width']-q['spatial']),np.log1p(y['faces'])]
        xx[sid]=vals
    return xx,arms


def rank(xx,arms,labels):
    ids=sorted(xx)
    rng=np.random.default_rng(42)
    order=rng.permutation(ids)
    predictions={}
    for fold in range(5):
        valid=set(order[fold::5])
        train=set(ids)-valid
        assert len(train)==48 and not train.intersection(valid)
        x=[];y=[]
        for sid in sorted(train):
            ks=sorted(xx[sid])
            z=np.array([xx[sid][k] for k in ks])
            score=np.array([labels[sid][k][NORM] for k in ks])
            x.append(z-z.mean(axis=0))
            y.extend(score-score.mean())
        x=np.vstack(x)
        std=x.std(0).clip(.0001)
        x=np.clip(x/std,-4,4)
        weights=np.linalg.solve(x.T@x+len(x)*.5*np.eye(x.shape[1]),x.T@np.array(y))
        for sid in valid:
            ks=sorted(xx[sid])
            z=np.array([xx[sid][k] for k in ks])
            score=np.clip((z-z.mean(0))/std,-4,4)@weights
            pick=ks[int(np.argmax(score))]
            before=arms[sid]
            if before in ks:
                advantage=float(score.max()-score[ks.index(before)])
            else:advantage=0.
            predictions[sid]=dict(fold=fold,previous=before,primary=pick if advantage>.02 else before,
                 unguarded=pick if before in ks else before,advantage=advantage)
    return predictions


def main():
    fp={p.name+str(p.parent.name):digest(p) for p in (D/'sealed.json',D/'paired.json',I/'details/sealed.json',
                                                      I/'fill_vote/sealed.json',I/'fill_candidates/sealed.json')}
    pin(OUT/'protocol.json',dict(fingerprints=fp,script=digest(Path(__file__)),seed=42,folds=5,group='query part',
        gate='preliminary rank gain >= .01 without net hurt by count; require future independent data',
        regularization=.5,margin=.02))
    xx,arms=rows()
    scores={r['id']:r['metrics'] for r in read(D/'paired.json')}
    pred=rank(xx,arms,scores)
    pin(OUT/'folds.json',pred)
    ids=sorted(pred)
    b=np.random.default_rng(42).integers(60,size=(10000,60))
    out={}
    for k in ('previous','primary','unguarded'):
        a=np.array([scores[i][pred[i][k]][NORM] for i in ids])
        if k=='previous':base=a
        d=a-base
        out[k]=dict(mean=float(a.mean()),gain=int(sum(d>1e-6)),hurt=int(sum(d< -1e-6)),
              delta=float(d.mean()),paired_ci95=np.quantile(d[b].mean(1),[.025,.975]).tolist(),
              folds=[float(np.mean([v for v,i in zip(d,ids) if pred[i]['fold']==f])) for f in range(5)])
    r=out['primary']
    publish(OUT/'report.json',dict(n=len(ids),methods=out,advance=r['delta']>=.01 and r['gain']>=r['hurt']))


if __name__=='__main__':
    os.umask(0o077)
    main()

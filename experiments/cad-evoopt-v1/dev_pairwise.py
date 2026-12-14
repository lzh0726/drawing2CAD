"""Shadow ranker. Fit on the disjoint 596 training cases and lock predictions before joining dev scores."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from bench_manifest import MAN, RUN, digest, lines, publish, read, write
from stage0_v2 import interval

ROOT=RUN/'diagnostics/pairwise'
K6=RUN/'diagnostics/dev_k6'
STAGE=RUN/'stage0'
FEATURES=('sil','aspect','edge','edge_recall','shade')


def inputs(views):
    a=np.array([[v[k] for k in FEATURES] for v in views])
    assert a.shape==(8,5) and np.isfinite(a).all()
    m=a.mean(0)
    return np.concatenate([m,m*m,a.std(0),np.sort(a,axis=0)[:2].mean(0)])


def fit(groups):
    # Center within each problem. This is equivalent to regressing pairwise differences.
    data=[]
    for x,y in groups:
        if len(y)<2: continue
        z=np.column_stack((x,y))
        data.append((z-z.mean(0))/np.sqrt(len(y)))
    z=np.vstack(data)
    x,y=z[:,:-1],z[:,-1]
    scale=np.maximum(np.linalg.norm(x,axis=0),1e-9)
    a=x/scale
    return np.linalg.solve(a.T@a+.05*np.eye(a.shape[1]),a.T@y)/scale


def picks(x,w,tau):
    quality=x@w
    mask=x[:,0]>=x[:,0].max()-tau
    return dict(free=int(quality.argmax()),protected=int(np.where(mask,quality,-np.inf).argmax()))


def train(dev_ids,tau):
    pilot=read(RUN/'stage0_v2_confirmation.json')
    ids=[c['id'] for c in pilot['cases']]
    assert ids==read(STAGE/'rft_confirmation_protocol.json')['ids']
    assert len(set(ids))==596 and not set(ids)&dev_ids
    data={}
    for case in pilot['cases']:
        sid=case['id']
        rows=[]
        for p in sorted((STAGE/'rft_confirmation'/sid).glob('*.json')):
            rec=read(p)
            r=rec['payload']
            assert r['id']==sid and r['key']==p.stem
            assert hashlib.sha256(json.dumps(r,sort_keys=True,separators=(',',':')).encode()).hexdigest()==rec['digest']
            rows.append((inputs(r['views']),r['norm_iou']))
        assert len(rows)==case['n']
        if rows:
            x,y=zip(*rows)
            data[sid]=(np.stack(x),np.array(y))
    assert sum(len(y) for x,y in data.values())==2070
    by_id={i:int(hashlib.sha256(i.encode()).hexdigest(),16)%5 for i in ids}
    cross={}
    for fold in range(5):
        w=fit(g for sid,g in data.items() if by_id[sid]!=fold)
        for sid,(x,y) in data.items():
            if by_id[sid]==fold:
                cross[sid]={k:y[i] for k,i in picks(x,w,tau).items()}
    result={}
    for mode in ('free','protected'):
        changes=np.array([cross.get(c['id'],{}).get(mode,0.)-c['v2'] for c in pilot['cases']])
        result[mode]={'delta':float(changes.mean()),'ci95':interval(changes)}
    return fit(data.values()),result


def seal():
    ids=[r['id'] for r in lines(MAN/'image_dev.jsonl')]
    assert len(ids)==len(set(ids))==60
    tau=read(RUN/'stage0_v2_lock.json')['tau_sil']
    w,cv=train(set(ids),tau)
    choices={}
    for sid in ids:
        source=read(K6/'sealed'/(sid+'.json'))
        candidates=[]
        for k,sha in enumerate(source['hashes']):
            path=RUN/'bench/base/A'/sid/f'a{k}.json'
            assert digest(path)==sha
            c=read(path)
            if c['valid_single']:
                candidates.append((hashlib.sha256(c['code'].strip().encode()).hexdigest(),k,inputs(c['views'])))
        if not candidates:
            choices[sid]=dict(free=None,protected=None)
            continue
        _,keys,x=zip(*sorted(candidates))
        choices[sid]={k:keys[i] for k,i in picks(np.stack(x),w,tau).items()}
        assert choices[sid]['protected'] in source['band']
    lock=dict(train_n=596,dev_n=60,train_dev_overlap=0,features=FEATURES,regularization=.05,tau=tau,
              script_sha256=digest(Path(__file__)),weights=w.tolist(),train_oof_delta_vs_v2=cv,choices=choices)
    write(ROOT/'policy.json',json.dumps(lock,sort_keys=True).encode(),True)
    print('training set OOF',cv,flush=True)


def report():
    p=read(ROOT/'policy.json')
    assert p['script_sha256']==digest(Path(__file__))
    r=read(K6/'report_60.json')
    assert r['all_complete'] and len(r['cases'])==60 and set(p['choices'])=={c['id'] for c in r['cases']}
    results={}
    for mode in ('free','protected'):
        deltas=[]
        for c in r['cases']:
            k=p['choices'][c['id']][mode]
            deltas.append((c['values'][k] if k is not None else 0.)-c['metrics']['v2'])
        d=np.array(deltas)
        results[mode]=dict(mean=r['means']['v2']+float(d.mean()),delta=float(d.mean()),ci95=interval(d),
                           better=int((d>1e-6).sum()),worse=int((d< -1e-6).sum()))
    publish(ROOT/'report.json',dict(n=60,v2=r['means']['v2'],results=results,policy_sha=digest(ROOT/'policy.json'),
            source_sha=digest(K6/'report_60.json'),scope='Dev-Evolve only. Exploratory. No changes to production or frozen models.'))
    print('Dev60',results)


if __name__=='__main__':
    os.umask(0o077)
    if not (ROOT/'policy.json').exists():seal()
    if (K6/'report_60.json').exists():report()

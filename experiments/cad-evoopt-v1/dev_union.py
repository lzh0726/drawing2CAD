"""Exploratory Dev-Evolve replay. Seal all image-only decisions before joining cached labels."""
import hashlib
import json
import os
import re

import numpy as np
from bench_manifest import RUN, MAN, digest, lines, read, write
from judge_v2 import KEYS, matrix

ARM=RUN/'bench/base'
K6=RUN/'diagnostics/dev_k6'
OUT=RUN/'diagnostics/dev_union'
OLD=RUN/'stage0/features'
LOCK=RUN/'stage0_v2_lock.json'


def check(ok,message):
    if not ok: raise ValueError(message)


def select(pool):
    if not pool: return None
    floor=max(x['sil'] for x in pool.values())-.025
    return min((k for k in pool if pool[k]['sil']>=floor),key=lambda k:(-pool[k]['J'],k))


def decisions(old,new):
    # A repeated code contributes once to the union, using its current rendering.
    union=old|new
    a,b=select(new),select(union)
    accept=(a is not None and union[b]['J']>new[a]['J']+.003 and union[b]['sil']>=new[a]['sil']-.02)
    return dict(old=select(old),new=a,union=b,guarded=b if accept else a)


def visual(views,weights):
    x=matrix(views)
    return dict(sil=float(x[:,0].mean()),J=float(x.mean(axis=0)@weights))


def collect(sid,weights,protocol,arm_sha):
    old,new,keys={},{},[]
    for path in sorted((OLD/sid).glob('*.json')):
        row=read(path)
        check(row['id']==sid and row['key']==path.stem and re.fullmatch('[0-9a-f]{64}',path.stem)
              and row['protocol_sha256']==protocol,'Historical receipt mismatch '+sid)
        old[path.stem]=visual(row['views'],weights)
    check(old,'Missing historical pool '+sid)
    seal=read(K6/'sealed'/(sid+'.json'))
    paths=[ARM/'A'/sid/f'a{i}.json' for i in range(6)]
    check(seal['id']==sid and seal['protocol_sha256']==arm_sha and seal['hashes']==[digest(p) for p in paths],
          'New candidate receipt mismatch '+sid)
    for path in paths:
        row=read(path)
        if not row['valid_single']:
            keys.append(None)
            continue
        key=hashlib.sha256(row['code'].strip().encode()).hexdigest()
        keys.append(key)
        score=visual(row['views'],weights)
        check(abs(score['J']-row['judge_score'])<1e-10 and abs(score['sil']-row['sil'])<1e-10,
              'New image scores changed '+sid)
        new[key]=dict(J=row['judge_score'],sil=row['sil'])
    choice=decisions(old,new)
    k=seal['choice']['v2']
    check(choice['new']==(None if k is None else keys[k]),'New winner mismatch '+sid)
    return dict(id=sid,old=old,new=new,new_keys=keys,hashes=seal['hashes'],choice=choice)


def freeze():
    ids=[r['id'] for r in lines(MAN/'image_dev.jsonl')]
    protocol=read(RUN/'stage0/protocol.json')
    arm=read(ARM/'blind_protocol.json')
    check(len(ids)==len(set(ids))==60 and sorted(ids)==sorted(protocol['splits']['dev_evolve'])
          and ids==[x['id'] for x in lines(MAN/'bench.jsonl')[:60]] and arm['manifest']==digest(MAN/'bench.jsonl'),
          'Development manifest mismatch')
    release=RUN/'stage0_judge_release.json'
    policy=read(LOCK)
    live=read(release)
    check(live['gate_passed'] and arm['weights']==digest(release) and policy['version']=='v2'
          and policy['weight_keys']==list(KEYS) and live['weights']==policy['weights']
          and live['tau_sil']==policy['tau_sil']==.025,'Expected locked v2 release')
    arm_sha=digest(ARM/'blind_protocol.json')
    cases=[collect(sid,policy['weights'],protocol['protocol_sha256'],arm_sha) for sid in ids]
    return dict(lock_sha256=digest(LOCK),protocol_sha256=arm_sha,manifest_sha256=digest(MAN/'image_dev.jsonl'),
                weights=policy['weights'],tau_sil=.025,cases=cases)


def score(case,row):
    sid=case['id']
    check(row['id']==sid and len(row['values'])==6 and row['choice']==read(K6/'sealed'/(sid+'.json'))['choice'],
          'Dev K6 scores misaligned '+sid)
    old={k:float(read(OLD/sid/(k+'.json'))['norm_iou']) for k in case['old']}
    new={}
    for key,value in zip(case['new_keys'],row['values']):
        if key is None:
            check(value==0,'Invalid candidate has a label '+sid)
        else:
            check(abs(new.setdefault(key,value)-value)<=1e-6,'Duplicate label mismatch '+sid)
    union=old|new
    check(all(0<=v<=1 for pool in (new,old) for v in pool.values()),'Invalid Norm IoU '+sid)
    pools=dict(old=old,new=new,union=union)
    metrics={name:pools.get(name,union).get(key,0.) for name,key in case['choice'].items()}
    check(abs(metrics['new']-row['metrics']['v2'])<=1e-6,'New baseline changed '+sid)
    metrics.update({'oracle_'+k:max(v.values(),default=0.) for k,v in pools.items()})
    return dict(id=sid,choice=case['choice'],counts={k:len(v) for k,v in pools.items()},metrics=metrics,
                delta_vs_new={k:v-metrics['new'] for k,v in metrics.items() if k!='new'})


def summarize(cases):
    means={k:float(np.mean([c['metrics'][k] for c in cases])) for k in cases[0]['metrics']}
    draws=np.random.default_rng(42).integers(0,len(cases),size=(10000,len(cases)))
    paired={}
    for name in cases[0]['delta_vs_new']:
        d=np.array([c['delta_vs_new'][name] for c in cases])
        paired[name]=dict(delta=float(d.mean()),improved=int((d>1e-6).sum()),tied=int((abs(d)<=1e-6).sum()),
                          worse=int((d< -1e-6).sum()),ci95=np.quantile(d[draws].mean(1),[.025,.975]).tolist())
    return dict(n=len(cases),means=means,paired_vs_new=paired,cases=cases,
                scope='Exploratory Dev-Evolve only. Historical candidates were included in v2 calibration on 260 cases. Not independent evaluation.',
                method='Norm IoU. Empty choices count as zero. Union deduplicates by code SHA, preferring new. Guarded keeps new unless union improves J by >0.003 and loses at most 0.02 silhouette. Oracles cover whole pools.',
                uncertainty='Paired bootstrap of mean differences, 10000 draws over cases, seed 42. Ties within 1e-6.')


def main():
    os.umask(0o077)
    frozen=freeze()
    OUT.mkdir(parents=True,exist_ok=True)
    seal=OUT/'sealed.json'
    report=K6/'report_60.json'
    if not seal.exists():
        write(seal,json.dumps(frozen,sort_keys=True,allow_nan=False).encode(),immutable=True)
    check(read(seal)==frozen,'Frozen image choices changed')
    if not report.exists():
        print('Sealed 60 cases. Awaiting dev_k6 report.')
        return
    data=read(report)
    check(data['all_complete'] and data['n']==data['total']==len(data['cases'])==60,'Incomplete dev_k6 report')
    rows={r['id']:r for r in data['cases']}
    check(set(rows)=={c['id'] for c in frozen['cases']},'Dev K6 cohort mismatch')
    result=summarize([score(c,rows[c['id']]) for c in frozen['cases']])
    result.update(seal_sha256=digest(seal),dev_k6_sha256=digest(report))
    write(OUT/'report_60.json',json.dumps(result,sort_keys=True,allow_nan=False).encode(),immutable=True)
    print(result['scope'],result['means'],result['paired_vs_new'])


if __name__=='__main__':
    main()

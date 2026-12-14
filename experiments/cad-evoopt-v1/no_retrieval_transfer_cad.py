"""Retrospective 512, fixed prospective reconstruction. No score access before sealing."""
import base64
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor,as_completed

import numpy as np
from bench_manifest import RUN,digest,lines,publish,read
from iter2_joint import pin,sha,FIELDS,NORM,SCALE,RAW
from no_retrieval_transfer import inputs,DATA,P,N,OUT as PRE
from no_retrieval_fork import measure
from no_retrieval_programs import assemble
from no_retrieval_complex import make
from no_retrieval_union import choose
import no_retrieval_mass as mass

ROOT=RUN/'no_retrieval'
OUT=ROOT/'transfer512_cad_v1'
FIXED=ROOT/'fresh128_v1/prospective/protocol.json'
ARMS=('C','anchored','p32','p64','high','union','protected')


def state(phase,**data):
    publish(OUT/'progress.json',dict(phase=phase,pid=os.getpid(),total=N,**data))


def protocol():
    config=read(FIXED)
    assert config['retrieval'] is False and config['n']==128
    assert all(digest(Path(s+'.py'))==h for s,h in config['files'].items())
    old=read(PRE/'protocol.json')
    assert old['retrieval'] is False and old['n']==N and old['generator']==digest(P/'report.json')
    assert old['data']==digest(DATA/'report.json')
    assert all(digest(Path(s))==h for s,h in old['files'].items())
    report=read(P/'report.json')
    assert report['policy']==digest(P/'policy.json')
    policy=read(P/'policy.json')
    assert policy['topology']=='A_mtp' and policy['lora'] is False and policy['model']==report['model']
    assert policy['blind']==read(P/'blind_protocol.json') and policy['blind']['manifest']==digest(DATA/'images.jsonl')
    assert policy['protocol']==read(DATA/'report.json')['protocol']
    return dict(n=N,source='retrospective 512, unaugmented same-case ABC predictions only',retrieval=False,
        arms=list(ARMS),parent=digest(PRE/'sealed.json'),recipe=digest(FIXED),runner=digest(Path(__file__)),
        weights=config['weights'],scoring=config['scoring'],bootstrap=10000,seed=42,
        primary='union vs C, paired mean gain >= .01, CI95 lower > 0, no loss on Raw, Scale or single, zero timeouts',
        secondary='union vs anchor, protective veto if <=.005 image gain or silhouette or wire falls >.005',
        fallback='retain C on unavailable replay, all 512 in denominator')


def load():
    rows,seals=inputs()
    parent=read(PRE/'sealed.json')
    assert parent['protocol']==digest(PRE/'protocol.json') and set(parent['rows'])==set(seals['C'])
    rec={}
    for i,h in parent['rows'].items():
        f=PRE/'blind'/(i+'.json')
        assert digest(f)==h
        r=read(f)
        assert r['id']==i and r['protocol']==parent['protocol']
        assert r['pool']['C']['code']==seals['C'][i]
        assert all(sha(x['code'])==x['sha'] for x in r['pool'].values())
        rec[i]={k:r['pool'][r['arms'][k]]['code'] for k in ('C','guarded','anchored')}
    return rows,rec


def solve(worker,row,prev,lo,hi):
    # Apply the same visual score as before the scale/datum adjustment.
    c,g,a=(prev[k] for k in ('C','guarded','anchored'))
    base=measure(worker,row,c)
    sel=base if g==c else measure(worker,row,g)
    fixed=sel if a==g else base if a==c else measure(worker,row,a,False)
    if not all(x and x['span']>0 for x in (base,sel,fixed)):
        return {k:prev.get(k,c) for k in ARMS},{},'unavailable'
    start={**sel,**fixed}
    assert start['code']==a
    objs={k:assemble(row,h,worker,dict(C=base,anchored=start.copy())) for k,h in [('p32',lo),('p64',hi)]}
    objs['extra']=make(row,hi,worker,dict(pool=dict(C=base,anchored=start)))
    pick=choose(objs)
    result={'C':c,'anchored':a}
    for k in ('p32','p64','high','union'):
        src,key=pick[k]
        win=objs[src]['pool'][key]
        result[k]=win['code']
    better=win['score']>start['score']+.005 and all(win[k]>=start[k]-.005 for k in ('reg','wire'))
    result['protected']=result['union'] if better else a
    return result,pick,'ok'


def predict():
    from no_retrieval_fit64 import predict as fine
    state('images')
    rows,rec=load()
    state('fields')
    lo,_,w0=mass.hints(rows)
    hi,w1=fine(rows)
    assert [w0,w1]==read(OUT/'protocol.json')['weights']
    for x,n in ((lo,32),(hi,64)):assert x.shape==(N,n,n,n) and np.isfinite(x).all()
    mass.OUT=OUT
    worker=mass.sandbox()
    sig=digest(OUT/'protocol.json')
    def one(j):
        row=rows[j]
        i=row['id']
        f=OUT/'blind'/(i+'.json')
        if not f.exists():
            codes,pick,status=solve(worker,row,rec[i],lo[j],hi[j])
            pin(f,dict(id=i,protocol=sig,status=status,choices=pick,
                blobs={sha(v):v for v in codes.values()},arms={k:sha(v) for k,v in codes.items()}))
        item=read(f)
        assert item['protocol']==sig and item['id']==i and set(item['arms'])==set(ARMS)
        assert all(item['arms'][k]==sha(rec[i][k]) for k in ('C','anchored'))
        return i,digest(f)
    done={}
    with ThreadPoolExecutor(14) as pool:
        for fut in as_completed([pool.submit(one,j) for j in range(N)]):
            i,h=fut.result()
            done[i]=h
            state('predict',n=len(done))
    assert len(done)==N
    pin(OUT/'sealed.json',dict(rows=done,protocol=sig))


def summarize(scores):
    ids=sorted(scores)
    assert len(ids)==N
    idx=np.random.default_rng(42).integers(N,size=(10000,N))
    def values(a,k=NORM):
        return np.array([scores[i][a][k] for i in ids],float)
    def compare(a,b):
        d=values(a)-values(b)
        return dict(delta=float(d.mean()),ci95=np.quantile(d[idx].mean(1),[.025,.975]).tolist(),
            wins=int((d>1e-6).sum()),losses=int((d< -1e-6).sum()),high_hurt=int(((values(b)>=.78)&(d<-.08)).sum()))
    table={a:dict(**{k:float(values(a,k).mean()) for k in FIELDS},timeouts=int(values(a,'timeout').sum()),
        count70=int((values(a)>=.70).sum()),vs_C=compare(a,'C')) for a in ARMS}
    u=table['union']
    d=u['vs_C']
    ok=d['delta']>=.01 and d['ci95'][0]>0 and not any(q['timeouts'] for q in table.values())
    ok=ok and all(u[k]>=table['C'][k] for k in (RAW,SCALE,'valid_single'))
    return dict(arms=table,primary_pass=ok,above_target=u[NORM]>.70,vs_anchor=compare('union','anchored'),
                protected_vs_union=compare('protected','union'))


def score():
    assert read(OUT/'protocol.json')==protocol()
    sealed=read(OUT/'sealed.json')
    assert sealed['protocol']==digest(OUT/'protocol.json')
    _,rec=load()
    assert set(sealed['rows'])==set(rec)
    cache={}
    for i,h in sealed['rows'].items():
        f=OUT/'blind'/(i+'.json')
        assert digest(f)==h
        t=read(f)
        assert t['protocol']==sealed['protocol'] and t['id']==i and set(t['arms'])==set(ARMS)
        assert all(t['arms'][k]==sha(rec[i][k]) for k in ('C','anchored'))
        assert set(t['arms'].values())==set(t['blobs']) and all(sha(v)==k for k,v in t['blobs'].items())
        cache[i]=t
    from score_stage import p1
    fp=''.join(digest(p1.LEGACY/k) for k in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==read(OUT/'protocol.json')['scoring']
    assert digest(DATA/'refs.jsonl')==read(DATA/'report.json')['references']
    refs=lines(DATA/'refs.jsonl')
    assert len(refs)==N and {r['id'] for r in refs}==set(rec)
    def one(r):
        i=r['id']
        path=Path(r['step_path']).resolve()
        assert path.is_relative_to(Path('/data/lzh/cache/cad_evoopt_v1/confirm512')) and digest(path)==r['step_sha256']
        def metric(h):
            code=cache[i]['blobs'][h]
            key=sha(r['step_sha256']+fp+code)+'.json'
            dest=OUT/'scores'/key
            if (PRE/'scores'/key).is_file():dest=PRE/'scores'/key
            if not dest.is_file():
                m=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',base64.b64encode(path.read_bytes()).decode())
                pin(dest,dict(**{f:m[f] for f in FIELDS},timeout=bool(m.get('scoring_timeout') or m.get('status')=='scoring_timeout')))
            m=read(dest)
            assert all(0<=m[k]<=1.000001 for k in FIELDS)
            return m
        return i,{k:metric(h) for k,h in cache[i]['arms'].items()}
    scores={}
    with ThreadPoolExecutor(12) as pool:
        for fut in as_completed([pool.submit(one,r) for r in refs]):
            i,m=fut.result()
            scores[i]=m
            state('score',n=len(scores))
    pin(OUT/'paired.json',scores)
    pin(OUT/'summary.json',dict(**summarize(scores),n=N,scoring=fp,retrieval=False,split='retrospective512',
        protocol=sealed['protocol'],seal=digest(OUT/'sealed.json'),scores=digest(OUT/'paired.json'),
        unavailable=sum(r['status']!='ok' for r in cache.values())))
    state('complete',n=N)


if __name__=='__main__':
    assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
    os.umask(0o077)
    OUT.mkdir(parents=True,exist_ok=True)
    if sys.argv[1:]==['score']:
        score()
    else:
        assert len(sys.argv)==1
        with (OUT/'driver.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:
                pin(OUT/'protocol.json',protocol())
                if not (OUT/'sealed.json').exists():predict()
                subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'score'],check=True)
            except Exception as exc:
                state('attention_required',error=type(exc).__name__)
                raise

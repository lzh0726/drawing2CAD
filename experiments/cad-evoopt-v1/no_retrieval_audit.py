"""Score sealed predictions, never choose an answer using the reference geometry."""
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import fcntl
import os
from pathlib import Path
import numpy as np
from bench_manifest import RUN, MAN, digest, read, lines, publish
from iter2_joint import BASE, pin, sha, NORM, SCALE, RAW, FIELDS
from no_retrieval_fork import OUT


def audit(folder,baseline='C'):
    seal=read(folder/'sealed.json')
    assert digest(folder/'protocol.json')==seal['protocol']
    protocol=read(folder/'protocol.json')
    assert protocol['retrieval'] is False and protocol['dataset']=='Dev-Evolve 60'
    rows={}
    for i,h in seal['rows'].items():
        file=folder/'blind'/(i+'.json')
        assert digest(file)==h
        obj=read(file)
        assert obj['id']==i and obj['protocol']==seal['protocol']
        assert all(v['sha']==sha(v['code']) for v in obj['pool'].values())
        rows[i]=obj
    ids=sorted(rows)
    assert len(ids)==60 and set(ids)=={r['id'] for r in lines(MAN/'image_dev.jsonl')}
    arms=sorted(rows[ids[0]]['arms'])
    assert all(sorted(v['arms'])==arms for v in rows.values())
    # References first become available after all predictions have been locked.
    from score_stage import p1
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    assert set(refs)==set(ids)
    hist={r['id']:r for r in read(BASE/'metrics/C_cases.json') if r['split']=='dev'}
    fp=''.join(digest(p1.LEGACY/k) for k in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==read(BASE/'metrics/C.json')['scoring_implementation']
    jobs={}
    for i,r in rows.items():
        assert hist[i]['code_sha256']==r['pool'][r['arms'][baseline]]['sha']
        for rec in r['pool'].values():
            jobs[(i,rec['sha'])]=rec['code']
    def one(k):
        i,s=k
        ref=refs[i]
        key=sha(ref['step_sha256']+fp+jobs[k])+'.json'
        new=folder/'scores'/key
        cache=RUN/'scoring_cache'/key
        if s==hist[i]['code_sha256']:
            m=hist[i]
        elif new.exists() or cache.exists():
            m=read(new if new.exists() else cache)
        else:
            blob=Path(ref['step_path']).read_bytes()
            assert hashlib.sha256(blob).hexdigest()==ref['step_sha256']
            m=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+jobs[k]+'\n```',base64.b64encode(blob).decode())
            publish(new,m)
        assert all(0<=float(m[f])<=1.000001 for f in FIELDS)
        return k,dict(**{f:m[f] for f in FIELDS},timeout=bool(m.get('scoring_timeout') or m.get('status')=='scoring_timeout'))
    with ThreadPoolExecutor(12) as workers:
        results=dict(workers.map(one,jobs))
    exact={}
    for i,r in rows.items():
        exact[i]={k:results[(i,v['sha'])] for k,v in r['pool'].items()}
    publish(folder/'paired.json',exact)
    picks={a:[rows[i]['arms'][a] for i in ids] for a in arms}
    picks['oracle_diagnostic']=[max(exact[i],key=lambda k:exact[i][k][NORM]) for i in ids]
    def values(a,f):
        return np.array([exact[i][k][f] for i,k in zip(ids,picks[a])],dtype=float)
    out={}
    boot=np.random.default_rng(42).integers(len(ids),size=(10000,len(ids)))
    ref=values(baseline,NORM)
    for a in picks:
        x=values(a,NORM)
        d=x-ref
        out[a]=dict(**{f:float(values(a,f).mean()) for f in FIELDS},
            timeouts=int(values(a,'timeout').sum()),delta=float(d.mean()),
            ci95=np.quantile(d[boot].mean(1),[.025,.975]).tolist(),
            gain=int((d>1e-6).sum()),hurt=int((d< -1e-6).sum()),high_hurt=int(((ref>=.78)&(d<-.08)).sum()),
            n70=int((x>=.70).sum()),sources=dict(Counter(picks[a])))
    assert abs(float(ref.mean())-.54979)<.00001
    primary=out['guarded']
    summary=dict(n=len(ids),status='complete',retrieval=False,split='Dev-Evolve',programs=len(jobs),arms=out,
        analytic_coverage=sum(any(k.startswith('section') for k in r['pool']) for r in rows.values()),
        primary_pass=bool(primary['delta']>=.01 and primary[RAW]>=out[baseline][RAW] and
            primary['valid_single']==1.0 and not primary['timeouts']),
        results_sha256=digest(folder/'paired.json'),protocol=seal['protocol'],seal=digest(folder/'sealed.json'),
        scoring=fp,script=digest(Path(__file__)))
    pin(folder/'summary.json',summary)
    publish(folder/'progress.json',dict(phase='complete',n=len(ids)))


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    with (OUT/'audit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        audit(OUT)

"""Transfer the locked Dev60 rules to previously generated ABC answers on 512 other images.
Reads only the original unaugmented prediction seals, their same-case images and outputs.
Only the separate score process imports the reference loader after all choices are signed.
"""
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from bench_manifest import RUN,digest,read,lines,publish
from iter2_joint import pin,sha,FIELDS,NORM,RAW,SCALE,BASE
from no_retrieval_fork import measure,section,choose,cp
from no_retrieval_datum import predict as transfer

ROOT=RUN/'iteration2/confirm512'
DATA=ROOT/'data'
P=ROOT/'predict'
OUT=RUN/'no_retrieval/transfer512_v1'
N=512
ARMS=['C','fork','guarded','anchored']
SCRIPTS=['no_retrieval_transfer.py','no_retrieval_fork.py','no_retrieval_datum.py','iter2_rank.py','iter2_wire.py',
         'iter27_planes.py','iter28_section.py','iter28_gate.py','iter30_circles.py','size_slots.py','joint_c.py',
         'evo_search.py','center_probe.py','geometry_sandbox/cad_worker_a6000.py','geometry_sandbox/cad_worker_bridge.py']


def inputs():
    assert digest(DATA/'report.json')=='2c30fd4dd4f9b2656af7bed21c1053246b11a95bf87b2f19c08f4318ef9050fb'
    report=read(DATA/'report.json')
    assert report['status']=='passed' and not any(report['overlaps'].values())
    assert report['images']==digest(DATA/'images.jsonl') and report['assets']==digest(DATA/'view_hashes.json')
    rows=lines(DATA/'images.jsonl')
    pix=read(DATA/'view_hashes.json')
    ids={r['id'] for r in rows}
    assert len(rows)==len(ids)==N and set(pix)==ids
    root=Path('/data/lzh/cache/cad_evoopt_v1/confirm512')
    for r in rows:
        assert set(r)=={'id','images'} and len(r['images'])==8
        assert all(Path(p).resolve().is_relative_to(root) for p in r['images'])
        assert pix[r['id']]==[digest(Path(p)) for p in r['images']]
    pred=read(P/'report.json')
    assert pred['status']=='completed' and pred['n']==N and pred['model']=='qwen4-35b'
    seals={}
    for s in 'ABC':
        p=P/s/'sealed.json'
        assert pred['sealed'][s]==digest(p)
        ob=read(p)
        assert ob['model']==pred['model'] and ob['stage']==s
        seals[s]={r['id']:r['code'] for r in ob['rows']}
        assert set(seals[s])==ids and len(ob['rows'])==N and all(r['valid_single'] for r in ob['rows'])
    return rows,seals


def predict():
    from joint_c import tune
    from evo_search import Search
    from run_final500 import check_source,JUDGE
    check_source()
    rows,seals=inputs()
    assert digest(JUDGE)==read(P/'blind_protocol.json')['weights']
    j=read(JUDGE)
    search=Search(SimpleNamespace(model='qwen4-35b',run=OUT),j['weights'],j['tau_sil'])
    search.render_cache=search.render_cache/'no_retrieval_transfer_v1'
    cp.OUT=OUT
    bridge=cp.sandbox()
    pin(OUT/'protocol.json',dict(population='previously used 512, other than Dev60; retrospective transfer only',
        retrieval=False,n=N,arms=ARMS,primary='anchored vs C',generator=digest(P/'report.json'),
        files={n:digest(Path(n)) for n in SCRIPTS},data=digest(DATA/'report.json'),
        gate='Mean Norm delta >=.010, paired 95% lower >0, no loss in Raw/Scale/single, no timeouts; 0.70 target separate.',
        seed=42,bootstrap=10000,inputs='eight images and same-instance pure frozen A/B/C only; no bank or prior selections'))
    h=digest(OUT/'protocol.json')
    def one(row):
        i=row['id']
        dest=OUT/'blind'/(i+'.json')
        if not dest.exists():
            initial={s:seals[s][i] for s in 'ABC'}
            pre={}
            for s in 'BA':
                w=read(P/s/i/'winning.json')
                original=w['winner']
                assert original['valid_single'] and original['code']==initial[s]
                key=original['code'],w['sil_floor']
                if key not in pre:
                    trial,_=tune(search,row,original,w['sil_floor'])
                    assert trial['valid_single']
                    pre[key]=trial['code']
                initial['joint_'+s]=pre[key]
            pool,cache={},{}
            for k,code in initial.items():
                if code not in cache:cache[code]=measure(bridge,row,code)
                if cache[code]:pool[k]=cache[code]
            if 'C' not in pool:
                obj=dict(pool={'C':dict(sha=sha(initial['C']),code=initial['C'])},
                         arms={a:'C' for a in ARMS},replay_failed=True,section_count=0,datum_failed=False)
            else:
                branches=[k for k in ['joint_B','joint_A','A','B'] if k in pool]
                gray=np.stack([cv2.imread(f,cv2.IMREAD_GRAYSCALE) for f in row['images']])
                extra=[]
                for axis in range(3):
                    q=section(bridge,row,gray,pool['C'],axis)
                    if q:
                        k='section_'+str(axis)
                        extra.append(k)
                        pool[k]=q
                arms=dict(C='C',fork=choose(pool,branches),guarded=choose(pool,branches+extra,True))
                corrected=transfer(bridge,row,dict(pool=pool,arms=arms))
                key=corrected['arms']['guarded']
                pool['anchored']=corrected['pool'][key]
                arms['anchored']='anchored'
                obj=dict(pool={k:dict(code=pool[k]['code'],sha=pool[k]['sha']) for k in set(arms.values())},
                         arms=arms,replay_failed=False,section_count=len(extra),datum_failed='anchor_span' in corrected['fallback'])
            pin(dest,dict(id=i,protocol=h,**obj))
        rec=read(dest)
        assert rec['protocol']==h and rec['id']==i and rec['pool']['C']['code']==seals['C'][i]
        return i,digest(dest)
    done={}
    with ThreadPoolExecutor(14) as pool:
        for fut in as_completed([pool.submit(one,r) for r in rows]):
            i,v=fut.result()
            done[i]=v
            publish(OUT/'progress.json',dict(phase='predict',n=len(done),total=N,pid=os.getpid()))
    pin(OUT/'sealed.json',dict(protocol=h,rows=done))


def score():
    rec=read(OUT/'sealed.json')
    assert rec['protocol']==digest(OUT/'protocol.json') and len(rec['rows'])==N
    assert read(OUT/'protocol.json')['files']=={n:digest(Path(n)) for n in SCRIPTS}
    _,seals=inputs()
    cache={}
    for i,v in rec['rows'].items():
        p=OUT/'blind'/(i+'.json')
        assert digest(p)==v
        r=read(p)
        assert r['id']==i and r['protocol']==rec['protocol'] and r['pool']['C']['code']==seals['C'][i]
        assert set(r['arms'])==set(ARMS) and all(t['sha']==sha(t['code']) for t in r['pool'].values())
        cache[i]=r
    assert set(cache)==set(seals['C'])
    from score_stage import p1
    fp=''.join(digest(p1.LEGACY/k) for k in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==read(BASE/'metrics/C.json')['scoring_implementation']
    assert digest(DATA/'refs.jsonl')==read(DATA/'report.json')['references']
    refs=lines(DATA/'refs.jsonl')
    assert set(cache)=={r['id'] for r in refs} and len(refs)==N
    def one(ref):
        i=ref['id']
        p=Path(ref['step_path']).resolve()
        assert p.is_relative_to(Path('/data/lzh/cache/cad_evoopt_v1/confirm512')) and digest(p)==ref['step_sha256']
        def metric(k):
            code=cache[i]['pool'][k]['code']
            dest=OUT/'scores'/(sha(ref['step_sha256']+fp+code)+'.json')
            if not dest.exists():
                m=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',base64.b64encode(p.read_bytes()).decode())
                pin(dest,dict(**{f:m[f] for f in FIELDS},timeout=bool(m.get('scoring_timeout') or m.get('status')=='scoring_timeout')))
            m=read(dest)
            assert all(0<=m[f]<=1.000001 for f in FIELDS)
            return m
        return i,{a:metric(k) for a,k in cache[i]['arms'].items()}
    scores={}
    with ThreadPoolExecutor(12) as pool:
        for fut in as_completed([pool.submit(one,r) for r in refs]):
            i,m=fut.result()
            scores[i]=m
            publish(OUT/'progress.json',dict(phase='score',n=len(scores),total=N,pid=os.getpid()))
    pin(OUT/'paired.json',scores)
    boot=np.random.default_rng(42).integers(N,size=(10000,N))
    out={}
    def values(a,k):
        return np.array([scores[i][a][k] for i in sorted(scores)],dtype=float)
    for a in ARMS:
        d=values(a,NORM)-values('C',NORM)
        out[a]=dict(**{k:float(values(a,k).mean()) for k in FIELDS},delta=float(d.mean()),
                    ci95=np.quantile(d[boot].mean(axis=1),[.025,.975]).tolist(),timeouts=int(values(a,'timeout').sum()),
                    gain=int((d>1e-6).sum()),hurt=int((d< -1e-6).sum()),high_hurt=int(((values('C',NORM)>=.78)&(d<-.08)).sum()),
                    n70=int((values(a,NORM)>=.70).sum()))
    z=out['anchored']
    passed=z['delta']>=.01 and z['ci95'][0]>0 and not any(x['timeouts'] for x in out.values())
    passed=passed and all(z[k]>=out['C'][k] for k in (RAW,SCALE,'valid_single'))
    pin(OUT/'summary.json',dict(n=N,arms=out,retrieval=False,split='retrospective512',scoring=fp,
        protocol=rec['protocol'],seal=digest(OUT/'sealed.json'),scores=digest(OUT/'paired.json'),
        primary_pass=passed,above_target=z[NORM]>.70,choice_counts=dict(Counter(r['arms']['guarded'] for r in cache.values())),
        unavailable=sum(r['replay_failed'] for r in cache.values()),datum_failed=sum(r['datum_failed'] for r in cache.values())))
    publish(OUT/'progress.json',dict(phase='complete',n=N))


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    OUT.mkdir(exist_ok=True,parents=True)
    if sys.argv[1:]==['score']:
        score()
    else:
        assert len(sys.argv)==1
        with (OUT/'driver.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (OUT/'sealed.json').exists():predict()
            subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'score'],check=True)

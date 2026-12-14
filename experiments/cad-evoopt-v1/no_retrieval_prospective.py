"""One-way blind reconstruction, followed by a separate frozen OCCT scorer."""
import base64
import fcntl
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from bench_manifest import RUN,digest,read,lines,publish
from iter2_joint import pin,sha,FIELDS,NORM,SCALE,RAW,BASE
from no_retrieval_abc import check,driver,ROOT,SPLIT,OUT as PRE,IMAGES
from no_retrieval_fork import choose,measure,section
from no_retrieval_datum import predict as anchor
from no_retrieval_programs import assemble
from no_retrieval_complex import make
from no_retrieval_union import choose as combine
import no_retrieval_mass as mass

OUT=ROOT/'prospective'
STAGES=('B0','A','B','C')
ARMS=(*STAGES,'anchored','p32','p64','high','union')
N=128
SCRIPTS=('no_retrieval_prospective no_retrieval_abc no_retrieval_datum no_retrieval_fork '
    'no_retrieval_mass no_retrieval_material no_retrieval_data64 no_retrieval_fit64 no_retrieval_complex '
    'no_retrieval_extrude no_retrieval_revolve no_retrieval_programs no_retrieval_layers no_retrieval_carve '
    'no_retrieval_union iter2_wire iter2_rank iter2_retrieval iter32_grid iter27_planes iter28_section iter28_gate '
    'iter28_prism iter30_circles joint_c center_probe evo_search size_slots geometry_sandbox/cad_worker_bridge '
    'geometry_sandbox/cad_worker_a6000').split()


def state(phase,**kw):
    publish(OUT/'progress.json',dict(phase=phase,pid=os.getpid(),**kw))


def protocol():
    nr=RUN/'no_retrieval'
    ids,_=check()
    assert len(ids)==N and read(PRE/'policy.json')['split']==digest(SPLIT/'report.json')
    return dict(split=digest(SPLIT/'report.json'),policy=digest(PRE/'policy.json'),n=N,
        arms=list(ARMS),retrieval=False,files={s:digest(Path(s+'.py')) for s in SCRIPTS},
        weights=[digest(nr/'material32_v2/material.safetensors'),digest(nr/'material64_v1/field.safetensors')],
        scoring=read(BASE/'metrics/C.json')['scoring_implementation'],
        primary='Union vs unchanged frozen ABC. All 128 cases. Paired Norm gain >= .01, CI95 lower > 0, no loss in Raw, Scale or valid single. Zero scoring timeouts.',
        secondary='Union vs p32 on prior dev gate, no Raw loss. Report all arms; never switch primary. Report union mean > .70 separately.',
        fallback='Missing or unusable C replay keeps original C for all derived arms. No substitution by another case.',
        seed=42,bootstrap=10000)


def verify():
    assert read(OUT/'protocol.json')==protocol()
    rep=read(PRE/'report.json')
    assert rep['policy']==digest(PRE/'policy.json') and rep['status']=='complete' and rep['n']==N
    ids={r['id'] for r in lines(IMAGES)}
    seals={}
    for s in STAGES:
        path=PRE/s/'sealed.json'
        assert digest(path)==rep['sealed'][s]
        data=read(path)
        assert data['model']==driver.MODEL and data['stage']==s and len(data['rows'])==N
        seals[s]={r['id']:r for r in data['rows']}
        assert set(seals[s])==ids
        for i,r in seals[s].items():
            p=PRE/s/i/'winning.json'
            assert Path(r['case_file'])==p
            record=read(p)
            assert record['stage']==s and all(record['winner'].get(k)==v for k,v in r.items())
    return seals


def solutions(search,worker,row,seals,lo,hi):
    from joint_c import tune
    i=row['id']
    codes={s:seals[s][i]['code'] or '' for s in STAGES}
    base=measure(worker,row,codes['C']) if seals['C'][i]['valid_single'] else None
    if not base or base['span']<=0:
        return {**codes,**{a:codes['C'] for a in ARMS if a not in codes}},{},'C_unavailable'
    seen={codes['C']:base}
    pool={'C':base}
    trials={}
    for s in 'BA':
        w=read(PRE/s/i/'winning.json')
        if not w['winner']['valid_single']:continue
        key=codes[s],w['sil_floor']
        if key not in trials:
            t,_=tune(search,row,w['winner'],w['sil_floor'])
            trials[key]=t['code'] if t['valid_single'] else codes[s]
        for k,code in [(s,codes[s]),('joint_'+s,trials[key])]:
            if code not in seen:seen[code]=measure(worker,row,code)
            if seen[code]:pool[k]=seen[code]
    gray=np.stack([cv2.imread(f,cv2.IMREAD_GRAYSCALE) for f in row['images']])
    keys=[k for k in ['joint_B','joint_A','A','B'] if k in pool]
    for axis in range(3):
        candidate=section(worker,row,gray,base,axis)
        if candidate:
            keys.append('section_'+str(axis))
            pool[keys[-1]]=candidate
    key=choose(pool,keys,True)
    tmp=anchor(worker,row,dict(pool=pool,arms={'guarded':key}))
    start={**pool[key],**tmp['pool'][tmp['arms']['guarded']]}
    assert sha(start['code'])==start['sha']
    objs={k:assemble(row,h,worker,dict(C=base,anchored=start.copy())) for k,h in [('p32',lo),('p64',hi)]}
    objs['extra']=make(row,hi,worker,dict(pool=dict(C=base,anchored=start)))
    choices=combine(objs)
    codes['anchored']=start['code']
    for a in ARMS:
        if a not in codes:
            src,k=choices[a]
            codes[a]=objs[src]['pool'][k]['code']
    return codes,dict(first=key,**choices),'anchor_fallback' if 'anchor_span' in tmp['fallback'] else 'ok'


def predict():
    from no_retrieval_fit64 import predict as fine
    from evo_search import Search
    seals=verify()
    rows=lines(IMAGES)
    h=digest(OUT/'protocol.json')
    parent=digest(PRE/'report.json')
    state('fields')
    lo,_,w0=mass.hints(rows)
    hi,w1=fine(rows)
    assert read(OUT/'protocol.json')['weights']==[w0,w1]
    for x,n in [(lo,32),(hi,64)]:assert x.shape==(N,n,n,n) and np.isfinite(x).all()
    j=read(driver.JUDGE)
    search=Search(SimpleNamespace(model=driver.MODEL,run=OUT),j['weights'],j['tau_sil'])
    search.render_cache=search.render_cache/'fresh128_v1'
    mass.OUT=OUT
    worker=mass.sandbox()
    def one(j):
        row=rows[j]
        i=row['id']
        p=OUT/'blind'/(i+'.json')
        if not p.exists():
            codes,choices,status=solutions(search,worker,row,seals,lo[j],hi[j])
            pin(p,dict(id=i,protocol=h,parent=parent,status=status,choices=choices,
                       blobs={sha(c):c for c in codes.values()},arms={a:sha(c) for a,c in codes.items()}))
        r=read(p)
        assert r['id']==i and r['parent']==parent and r['protocol']==h and set(r['arms'])==set(ARMS)
        return i,digest(p)
    done={}
    with ThreadPoolExecutor(12) as pool:
        for f in as_completed([pool.submit(one,j) for j in range(N)]):
            i,d=f.result()
            done[i]=d
            state('predict',n=len(done),total=N)
    pin(OUT/'sealed.json',dict(rows=done,protocol=h,parent=parent))


def summarize(scores):
    ids=sorted(scores)
    assert len(ids)==N
    boot=np.random.default_rng(42).integers(N,size=(10000,N))
    def values(a,k=NORM):
        return np.array([scores[i][a][k] for i in ids],float)
    def compare(a,b):
        d=values(a)-values(b)
        return dict(delta=float(d.mean()),ci95=np.quantile(d[boot].mean(1),[.025,.975]).tolist(),
            wins=int((d>1e-6).sum()),losses=int((d< -1e-6).sum()),high_hurt=int(((values(b)>=.78)&(d<-.08)).sum()))
    table={a:dict(**{k:float(values(a,k).mean()) for k in FIELDS},timeouts=int(values(a,'timeout').sum()),
            count70=int((values(a)>=.70).sum()),vs_C=compare(a,'C')) for a in ARMS}
    u=table['union']
    d=u['vs_C']
    ok=d['delta']>=.01 and d['ci95'][0]>0 and not any(q['timeouts'] for q in table.values())
    ok=ok and all(u[k]>=table['C'][k] for k in [RAW,SCALE,'valid_single'])
    rel=compare('union','p32')
    prior=rel['delta']>=.01 and u[RAW]>=table['p32'][RAW] and rel['high_hurt']<=1 and u['valid_single']==1 and not u['timeouts']
    return dict(arms=table,primary_pass=ok,above_70_fresh_only=u[NORM]>.70,secondary=rel,secondary_pass=prior)


def score():
    seals=verify()
    signed=read(OUT/'sealed.json')
    assert signed['protocol']==digest(OUT/'protocol.json') and signed['parent']==digest(PRE/'report.json')
    assert set(signed['rows'])==set(seals['C'])
    cache={}
    for i,h in signed['rows'].items():
        path=OUT/'blind'/(i+'.json')
        assert digest(path)==h
        r=read(path)
        assert r['protocol']==signed['protocol'] and r['id']==i and r['parent']==signed['parent']
        assert set(r['arms'])==set(ARMS) and set(r['arms'].values())==set(r['blobs'])
        assert all(sha(c)==k for k,c in r['blobs'].items())
        assert all(sha(seals[s][i]['code'] or '')==r['arms'][s] for s in STAGES)
        cache[i]=r
    from score_stage import p1
    fp=''.join(digest(p1.LEGACY/k) for k in ['cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'])
    assert fp==read(OUT/'protocol.json')['scoring']
    assert digest(SPLIT/'refs.jsonl')==read(SPLIT/'report.json')['refs']
    refs=lines(SPLIT/'refs.jsonl')
    assert len(refs)==N and {r['id'] for r in refs}==set(cache)
    def one(ref):
        i=ref['id']
        rec=cache[i]
        p=Path(ref['step_path']).resolve()
        assert p.is_relative_to(Path('/data/lzh/cache/cad_evoopt_v1/no_retrieval/fresh128_v1/private'))
        blob=p.read_bytes()
        assert digest(p)==ref['step_sha256']
        def metric(k):
            code=rec['blobs'][k]
            dest=OUT/'scores'/(sha(ref['step_sha256']+fp+code)+'.json')
            if not dest.exists():
                m=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',base64.b64encode(blob).decode())
                timeout=bool(m.get('scoring_timeout') or m.get('status')=='scoring_timeout')
                pin(dest,dict(**{f:m[f] for f in FIELDS},timeout=timeout))
            m=read(dest)
            assert all(0<=m[k]<=1.000001 for k in FIELDS)
            return m
        return i,{a:metric(k) for a,k in rec['arms'].items()}
    scores={}
    with ThreadPoolExecutor(12) as pool:
        for f in as_completed([pool.submit(one,r) for r in refs]):
            i,t=f.result()
            scores[i]=t
            state('score',n=len(scores),total=N)
    pin(OUT/'paired.json',scores)
    pin(OUT/'summary.json',dict(**summarize(scores),n=N,scoring=fp,protocol=signed['protocol'],
        seal=digest(OUT/'sealed.json'),scores=digest(OUT/'paired.json'),retrieval=False,
        fallbacks={s:sum(r['status']==s for r in cache.values()) for s in ['anchor_fallback','C_unavailable']}))
    state('complete',n=N)


def wait_for_generation():
    if (PRE/'report.json').exists():return
    rec=read(PRE/'state.json')
    assert rec['status']=='running'
    proc=Path('/proc')/str(rec['pid'])
    def same_process():
        try:return proc.joinpath('stat').read_text().rsplit(')',1)[1].split()[19]==rec['start_ticks']
        except FileNotFoundError:return False
    assert same_process() and proc.joinpath('cwd').resolve()==Path.cwd()
    assert b'no_retrieval_abc.py' in proc.joinpath('cmdline').read_bytes().split(b'\0')
    state('await_generation',parent=rec['pid'],protocol=digest(OUT/'protocol.json'))
    import time
    while same_process():
        if read(PRE/'state.json')['status'] in ('attention_required','completed'):break
        time.sleep(15)
    assert read(PRE/'state.json')['status']=='completed' and (PRE/'report.json').is_file()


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
                wait_for_generation()
                if not (OUT/'sealed.json').exists():predict()
                subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'score'],check=True)
            except Exception as exc:
                state('attention_required',error=type(exc).__name__)
                raise

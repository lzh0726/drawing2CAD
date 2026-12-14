"""Confirm the spatial reranker on Dev-Mine. No test or validation data in this job."""
import base64
import fcntl
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from bench_manifest import RUN, SIM, digest, read, publish, lines
from iter2_library import admit, training_code, ix
from iter2_joint import pin, sha, FIELDS, NORM, BASE
from iter2_bank import visual, cp
from iter3_details import assets, signature, score

OUT = RUN/'iteration2/spatial_mine200'
MIN_GAIN = .01


def state(phase):
    publish(OUT/'state.json', dict(pid=os.getpid(), phase=phase, at=time.time(),
            start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def predict(items):
    state('library')
    if not (OUT/'admitted.json').exists():
        admit(items, OUT)
    near = read(OUT/'admitted.json')['neighbors']
    assert set(near)=={q['id'] for q in items} and all(len(v)==3 for v in near.values())
    assert not {ix.query(q)[1] for q in items}.intersection(t['key'] for v in near.values() for t in v)
    assets({p['id']:p['key'] for row in near.values() for p in row})
    lock = digest(OUT/'admitted.json')
    bridge = cp.sandbox()
    state('blind_rank')

    def one(img):
        sid=img['id']
        path=OUT/'blind'/(sid+'.json')
        if not path.exists():
            target=signature(np.stack([cv2.cvtColor(cv2.imread(p),cv2.COLOR_BGR2GRAY) for p in img['images']]))
            candidates=[]
            for p in near[sid]:
                v=visual(bridge,img,training_code(p))
                with np.load(ix.CACHE/'ordered_rgb'/(p['id']+'.npz'),allow_pickle=False) as db:
                    assert str(db['key'])==p['key']
                    v['spatial']=score(target,signature(db['gray']))['spatial']
                candidates.append(v)
            good=[j for j,c in enumerate(candidates) if c['ok']]
            arms={k:max(good,key=lambda j:candidates[j][k],default=None) for k in ['value','spatial']}
            arms['first']=next(iter(good),None)
            pin(path,dict(id=sid,lock=lock,candidates=candidates,arms=arms))
        d=read(path)
        assert d['id']==sid and d['lock']==lock and len(d['candidates'])==3
        assert all(c['sha']==sha(training_code(p)) for c,p in zip(d['candidates'],near[sid]))
        return dict(id=sid,sha=digest(path))

    with ThreadPoolExecutor(max_workers=8) as pool:
        manifest=list(pool.map(one,items))
    assert digest(OUT/'admitted.json')==lock
    pin(OUT/'sealed.json',manifest)


def evaluate(cases):
    from score_stage import p1
    state('occt')
    refs={q['id']:q for q in cases}
    manifest=read(OUT/'sealed.json')
    assert len(manifest)==len(refs)==200 and {m['id'] for m in manifest}==refs.keys()
    fp=''.join(digest(p1.LEGACY/q) for q in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==read(BASE/'metrics/C.json')['scoring_implementation']
    near=read(OUT/'admitted.json')['neighbors']
    plans={}
    jobs={}
    for m in manifest:
        sid=m['id']
        path=OUT/'blind'/(sid+'.json')
        assert digest(path)==m['sha']
        d=read(path)
        plans[sid]=d['arms']
        for j,v in enumerate(d['candidates']):
            if v['ok']:
                code=training_code(near[sid][j])
                assert sha(code)==v['sha']
                jobs[sid,j]=code

    def one(key):
        sid,j=key
        ref=refs[sid]
        dest=OUT/'scores'/(sha(ref['step_sha256']+fp+jobs[key])+'.json')
        if not dest.exists():
            step=Path(ref['step_path'])
            assert digest(step)==ref['step_sha256']
            r=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+jobs[key]+'\n```',base64.b64encode(step.read_bytes()).decode())
            assert 0 <= r[NORM] <= 1.000001
            pin(dest,dict(**{k:r[k] for k in FIELDS},timeout=r.get('status')=='scoring_timeout'))
        return read(dest)
    with ThreadPoolExecutor(max_workers=8) as pool:
        scored=dict(zip(jobs,pool.map(one,jobs)))

    zero=dict.fromkeys(FIELDS,0)
    byid={}
    for sid in sorted(refs):
        scores={j:scored[sid,j] for j in range(3) if (sid,j) in scored}
        plans[sid]['oracle']=max(scores,key=lambda j:scores[j][NORM],default=None)
        byid[sid]={k:scores[j] if j is not None else zero for k,j in plans[sid].items()}
    draws=np.random.default_rng(42).integers(200,size=(10000,200))
    stats={}
    for k in ('value','spatial','first','oracle'):
        rows=[d[k] for d in byid.values()]
        delta=np.array([d[k][NORM]-d['value'][NORM] for d in byid.values()])
        stats[k]=dict(mean={f:float(np.mean([s[f] for s in rows])) for f in FIELDS},
                 gain=int((delta>1e-6).sum()),hurt=int((delta< -1e-6).sum()),delta=float(delta.mean()),
                 ci95=np.quantile(delta[draws].mean(1),[.025,.975]).tolist(),
                 switches=sum(a[k]!=a['value'] for a in plans.values()),timeouts=sum(bool(r.get('timeout')) for r in rows))
    spatial=stats['spatial']
    passed=(spatial['delta']>=MIN_GAIN and spatial['ci95'][0]>0 and not any(r['timeout'] for r in scored.values())
            and spatial['mean']['valid_single']>=stats['value']['mean']['valid_single'])
    pin(OUT/'paired.json',byid)
    pin(OUT/'report.json',dict(n=200,split='dev_mine',sample='training neighbors only',total_candidates=600,
        usable=len(jobs),timeouts=sum(v['timeout'] for v in scored.values()),methods=stats,
        pass_gate=passed,scoring=fp,protocol=digest(OUT/'protocol.json'),seal=digest(OUT/'sealed.json')))
    state('completed')


def main():
    audit=read(SIM/'split_audit.json')
    src=SIM/'phase1_cases.jsonl'
    assert audit['status']=='passed' and not any(audit['intersections'].values())
    assert digest(src)==audit['phase1_cases_sha256'] and digest(ix.PARENT)==audit['pool_candidates_sha256']
    cases=[r for r in lines(src) if r['split']=='dev_mine']
    ids={r['id'] for r in cases}
    assert len(cases)==len(ids)==200 and not ids.intersection(r['id'] for r in lines(ix.PARENT))
    items=[dict(id=r['id'],images=r['images']) for r in cases]
    files=[Path(__file__),Path('iter3_details.py'),Path('iter2_library.py'),Path('iter2_bank.py'),Path('iter2_index.py')]
    pin(OUT/'protocol.json',dict(phase1=digest(src),split=digest(SIM/'split_audit.json'),population='dev_mine 200',
         k=3,primary='spatial minus value on identical eligible training programs; empty set scores zero',
         gate='delta >= 0.01, paired lower CI > 0, no timeouts or loss in validity',seed=42,
         scripts={f.name:digest(f) for f in files}))
    predict(items)
    evaluate(cases)


if __name__=='__main__':
    os.umask(0o077)
    os.nice(8)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:main()
            except Exception:
                state('attention_required')
                raise

"""Test whether joint probes beat the incumbent C from exactly the same B inputs."""
import base64
import fcntl
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from bench_manifest import RUN, MAN, digest, lines, read, publish, write
from evo_search import Search
from joint_c import tune

BASE = RUN / 'bench/base'
OUT = RUN / 'iteration2/joint_after_B'
CONFIG = RUN / 'stage0_judge_release.json'
NORM = 'iou_paper_normalized'
SCALE = 'iou_scale_aligned'
RAW = 'iou_raw'
FIELDS = [NORM,SCALE,RAW,'iou_translation_aligned','valid_single']
WORKERS = 18


def sha(code):
    return hashlib.sha256(code.encode()).hexdigest()


def pin(path, obj):
    write(path, json.dumps(obj,sort_keys=True,allow_nan=False).encode(),immutable=True)


def protocol():
    files = [Path(n) for n in ('joint_c.py','size_slots.py','evo_geometry.py','evo_search.py',
                                'vista_judge.py','judge_v2.py','geometry_sandbox/cad_worker_a6000.py',
                                'geometry_sandbox/cad_worker_bridge.py',Path(__file__).name)]
    files += [CONFIG,BASE/'blind_protocol.json',MAN/'image_dev.jsonl',MAN/'image_val.jsonl']
    for k in 'BC':
        seal = BASE/k/'sealed.json'
        assert digest(seal)==read(BASE/'metrics'/(k+'.json'))['sealed_sha256']
        files += [seal,BASE/'metrics'/(k+'_cases.json')]
    assert digest(CONFIG)==read(BASE/'blind_protocol.json')['weights']
    assert all(digest(Path(k))==v for k,v in read(RUN/'diagnostics/joint_dimensions/plan.json')['hashes'].items())
    return dict(inputs={str(p):digest(p) for p in files},budget=32,
                treatment='coupled dimensions + role-aware slots from B, same frozen v2 acceptance',
                control='existing B -> C, frozen base',seed=42,bootstrap=10000,
                gate=dict(norm_min=0.005,scale_min=0.,raw_min=-0.01,single_min=0,timeout_max=0))


def predict(split):
    folder=OUT/split
    rows=lines(MAN/('image_'+split+'.jsonl'))
    inputs={r['id']:r for r in read(BASE/'B/sealed.json')['rows']}
    assert len(rows)==len({r['id'] for r in rows})==60
    j=read(CONFIG)
    search=Search(SimpleNamespace(model='qwen4-35b',run=folder),j['weights'],j['tau_sil'])
    search.render_cache=search.render_cache/'joint_after_B'
    def one(img):
        sid=img['id']
        assert set(img)=={'images','id'} and len(img['images'])==8
        w=read(BASE/'B'/sid/'winning.json')
        origin=w['winner']
        assert origin['valid_single'] and origin['code']==inputs[sid]['code']
        out=folder/'blind'/(sid+'.json')
        if not out.exists():
            # An identical start, search code, weights and lower bound imply identical probes.
            prev=read(BASE/'A'/sid/'winning.json')
            reused=False
            if split=='dev' and prev['winner']['code']==origin['code'] and prev['sil_floor']==w['sil_floor']:
                p=next(RUN/'diagnostics'/tag/'selected'/(sid+'.json') for tag in ('joint_dimensions','joint_confirm')
                       if (RUN/'diagnostics'/tag/'selected'/(sid+'.json')).is_file())
                cached=read(p)
                assert any(digest(k)==cached['before_hash'] and read(k)['code']==origin['code']
                           for k in (BASE/'A'/sid).glob('a?.json'))
                code,trials=cached['code'],cached['trials']
                reused=True
            else:
                result,trials=tune(search,img,origin,w['sil_floor'])
                assert result['valid_single'] and result['sil']>=max(w['sil_floor'],origin['sil']-.015)-1e-10
                code=result['code']
            assert len(trials)<=32
            publish(out,dict(id=sid,code=code,trials=trials,origin=sha(origin['code']),reused=reused))
        data=read(out)
        assert data['origin']==sha(origin['code']) and data['id']==sid
        return dict(id=sid,sha=digest(out),probes=len(data['trials']),reused=data['reused'])
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        manifest=list(pool.map(one,rows))
    pin(folder/'sealed.json',manifest)


def score(split):
    import score_stage as sc
    folder=OUT/split
    seal=read(folder/'sealed.json')
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']==split}
    assert len(refs)==len(seal)==60 and set(refs)=={r['id'] for r in seal}
    p=sc.p1
    fingerprint=''.join(digest(p.LEGACY/k) for k in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fingerprint==read(BASE/'metrics/C.json')['scoring_implementation']
    def one(r):
        sid=r['id']
        path=folder/'blind'/(sid+'.json')
        assert digest(path)==r['sha']
        code=read(path)['code']
        ref=refs[sid]
        blob=Path(ref['step_path']).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==ref['step_sha256']
        name=sha(ref['step_sha256']+fingerprint+code)+'.json'
        old=RUN/'scoring_cache'/name
        new=folder/'scores'/name
        if old.exists() or new.exists():
            m=read(old if old.exists() else new)
        else:
            m=p.transport.metric(p.runtime,p.bridge,'```python\n'+code+'\n```',base64.b64encode(blob).decode())
            if m.get('status')!='scoring_timeout':publish(new,m)
        assert all(0<=m[k]<=1+1e-6 for k in FIELDS)
        return dict(id=sid,code_sha256=sha(code),timeout=m.get('status')=='scoring_timeout',
                    **{k:m[k] for k in FIELDS})
    with ThreadPoolExecutor(max_workers=12) as pool:
        metrics=list(pool.map(one,seal))
    publish(folder/'metrics.json',metrics)
    return metrics


def summarize(split,metrics):
    def index(rows):
        m={x['id']:x for x in rows}
        assert len(m)==len(rows)==60
        return m
    cases=index(metrics)
    ids=sorted(cases)
    comparisons={}
    for k in 'BC':
        before=index([r for r in read(BASE/'metrics'/(k+'_cases.json')) if r['split']==split])
        assert sorted(before)==ids
        boot=np.random.default_rng(42).integers(60,size=(10000,60))
        out={}
        for key in FIELDS:
            a,b=[np.array([d[i][key] for i in ids],dtype=float) for d in (before,cases)]
            d=b-a
            out[key]=dict(before=float(a.mean()),after=float(b.mean()),delta=float(d.mean()),
                          ci95=np.quantile(d[boot].mean(1),[.025,.975]).tolist(),
                          gain=int((d>1e-6).sum()),hurt=int((d< -1e-6).sum()))
        comparisons[k]=out
    g=read(OUT/'protocol.json')['gate']
    control=comparisons['C']
    timeouts=sum(v['timeout'] for v in metrics)
    passed=all(control[f]['delta']>=g[key] for f,key in [
        (NORM,'norm_min'),(SCALE,'scale_min'),(RAW,'raw_min'),('valid_single','single_min')]) and timeouts<=g['timeout_max']
    seal=read(OUT/split/'sealed.json')
    return dict(n=len(ids),comparisons=comparisons,gate=passed,timeouts=timeouts,
                reused=sum(r['reused'] for r in seal),probes=sum(r['probes'] for r in seal),
                seal=digest(OUT/split/'sealed.json'),protocol=digest(OUT/'protocol.json'))


def run():
    pin(OUT/'protocol.json',protocol())
    for split in ('dev','val'):
        def stage(mode):
            publish(OUT/'state.json',dict(stage=mode,split=split,pid=os.getpid(),at=time.time()))
        stage('optimizing')
        predict(split)
        stage('scoring')
        result=summarize(split,score(split))
        assert protocol()==read(OUT/'protocol.json')
        publish(OUT/split/'report.json',result)
        if not result['gate']:
            stage('did_not_pass')
            return
    stage('passed')


if __name__=='__main__':
    os.umask(0o077)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:run()
        except Exception as e:
            publish(OUT/'failure.json',dict(kind=type(e).__name__,at=time.time()))
            raise

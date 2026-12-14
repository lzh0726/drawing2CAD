"""After visual retrieval, fit only selected training programs to dev images; keep paired control."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fcntl
import os
import base64

import numpy as np
from bench_manifest import RUN, MAN, digest, lines, publish, read
from iter2_bank import visual, OUT as BANK
from iter2_joint import pin, sha, FIELDS, NORM, BASE
from iter2_rank import cp
from size_slots import dimensions, prescribe

D=BANK/'dev'
OUT=RUN/'iteration2/adjust_train'


def optimize(code,original,evaluate):
    # All changes are relative to the same original program, including coupled moves.
    x=np.array([v for _,v,_ in dimensions(code)])
    history=[]
    best,vector,answer=original,np.zeros(len(x)),code
    def trial(z):
        nonlocal best,vector,answer
        change={i:float(x[i]*np.exp(u)) for i,u in enumerate(z) if abs(u)>1e-8}
        if not change:return original
        program=prescribe(code,change)
        rec=evaluate(program)
        take=(rec['ok'] and rec['value']>best['value']+.001 and
              rec['reg']>=original['reg']-.005 and rec['wire']>=original['wire']-.008)
        history.append(dict(hash=sha(program),edit=change,accepted=take,metric=rec))
        if take:
            best,vector,answer=rec,z.copy(),program
        return rec
    g=np.zeros(len(x));amp=np.zeros(len(x))
    for i in range(len(x)):
        values=[]
        for sign in (-1,1):
            z=np.zeros(len(x));z[i]=.095*sign
            item=trial(z)
            values.append(item['value']-original['value'] if item['ok'] else None)
        if all(s is not None for s in values):
            lo,hi=values
            # Fit a bounded 1-D parabola through the three visual measurements.
            amp[i]=max(abs(lo),abs(hi))
            g[i]=np.clip(.095*(hi-lo)/max(.01,-2*(hi+lo)),-.20,.20)
        else:
            for side,value in zip((-1,1),values):
                if value is not None and value>0:g[i]=.095*side;amp[i]=value
    if np.max(np.abs(g),initial=0.)>.005:
        trial(g)
        trial(.5*g)
    for i in np.argsort(-amp,kind='stable')[:3]:
        if amp[i]<.002:continue
        center=vector.copy()
        for sign in (-1,1):
            if len(history)>=22:break
            probe=center.copy();probe[i]+=.04*sign
            trial(probe)
    assert len(history)<=22
    if best['value']<=original['value']+.006:
        return code,original,history
    return answer,best,history


def generate():
    cases=lines(MAN/'image_dev.jsonl')
    assert len(cases)==60 and len({v['id'] for v in cases})==60
    hashes={s['id']:s['sha'] for s in read(D/'sealed.json')}
    assert set(hashes)=={s['id'] for s in cases}
    bridge=cp.sandbox()
    def one(img):
        sid=img['id']
        source=D/'blind'/(sid+'.json')
        assert digest(source)==hashes[sid]
        b=read(source)
        key=b['three'];code=b['codes'][key];m=b['visual'][key]
        assert sha(code)==m['sha'] and m['ok']
        out=OUT/'blind'/(sid+'.json')
        if not out.exists():
            if key.startswith('neighbor'):
                z,v,h=optimize(code,m,lambda candidate:visual(bridge,img,candidate))
            else:z,v,h=code,m,[]
            publish(out,dict(id=sid,old=m['sha'],code=z,metric=v,probes=h))
        r=read(out)
        assert r['old']==sha(code) and r['metric']['sha']==sha(r['code'])
        return dict(id=sid,sha=digest(out),key=key,changed=r['code']!=code,n=len(r['probes']))
    with ThreadPoolExecutor(max_workers=12) as ex:
        pin(OUT/'sealed.json',list(ex.map(one,cases)))


def evaluate():
    from score_stage import p1
    entries=read(OUT/'sealed.json')
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    assert digest(D/'sealed.json')==read(D/'report.json')['seal']
    refs={v['id']:v for v in lines(MAN/'bench_refs.jsonl') if v['split']=='dev'}
    old={v['id']:v for v in read(D/'paired.json')}
    assert len(entries)==len(refs)==len(old)==60
    fp=''.join(digest(p1.LEGACY/x) for x in ['cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'])
    assert fp==read(BASE/'metrics/C.json')['scoring_implementation']
    def measure(item):
        sid=item['id']
        path=OUT/'blind'/(sid+'.json')
        assert digest(path)==item['sha'] and item['key']==old[sid]['arm']
        before=old[sid]['metrics'][item['key']]
        after=before
        if item['changed']:
            truth=Path(refs[sid]['step_path'])
            assert digest(truth)==refs[sid]['step_sha256']
            code=read(path)['code']
            score=OUT/'scores'/(sha(fp+refs[sid]['step_sha256']+code)+'.json')
            if not score.exists():
                r=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',base64.b64encode(truth.read_bytes()).decode())
                publish(score,dict(**{k:r[k] for k in FIELDS},timeout=r.get('status')=='scoring_timeout'))
            after=read(score)
        return dict(id=sid,before=before,after=after)
    with ThreadPoolExecutor(max_workers=10) as pool:
        scores=list(pool.map(measure,entries))
    pin(OUT/'paired.json',scores)
    boot=np.random.default_rng(42).integers(60,size=(10000,60))
    metrics={}
    for k in FIELDS:
        a,b=[np.array([r[m][k] for r in scores],dtype=float) for m in ('before','after')]
        d=b-a
        metrics[k]=dict(before=float(a.mean()),after=float(b.mean()),delta=float(d.mean()),
            gain=int(sum(d>1e-6)),hurt=int(sum(d< -1e-6)),ci95=np.quantile(d[boot].mean(1),[.025,.975]).tolist())
    timeouts=sum(v['after'].get('timeout',False) for v in scores)
    publish(OUT/'report.json',dict(n=60,changes=sum(v['changed'] for v in entries),probes=sum(v['n'] for v in entries),
        timeouts=timeouts,metrics=metrics,advance=metrics[NORM]['delta']>=.01 and not timeouts
        and metrics['valid_single']['after']==1 and metrics['iou_scale_aligned']['delta']>=0))


if __name__=='__main__':
    os.umask(0o077)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),bank=digest(D/'sealed.json'),dev=digest(MAN/'image_dev.jsonl'),
            visual=digest(Path('iter2_bank.py')),max_probes=22,workers=12,seed=42,gate='Norm +.01 and Scale no loss; 60 valid; no timeout'))
        generate()
        evaluate()

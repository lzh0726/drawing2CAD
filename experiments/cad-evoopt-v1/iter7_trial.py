"""Controlled perturbation before Dev60. Never reads a holdout, val or test case."""
import base64
import fcntl
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

from bench_manifest import RUN, MAN, read, lines, digest, publish
from iter2_joint import pin, sha, NORM, FIELDS, BASE
from iter2_bank import OUT as BANK
from iter2_library import training_code, ix
from iter5_voxel import population
from iter6_rgb import INPUT
from iter7_field import fit, cp, dimensions, prescribe, CHECK, BUDGET

ROOT=RUN/'iteration2'
WARM=ROOT/'field_clean'
DEV=ROOT/'field_dev'
OLD=BANK/'dev'


def state(out,phase):
    publish(out/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
            start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def training():
    pool,train,held=population()
    lookup={pool[j]['id']:pool[j] for j in train}
    source=read(INPUT/'sealed.json')
    assert [v['id'] for v in source]==read(INPUT/'protocol.json')['ids']
    jobs=[]
    rng=np.random.default_rng(42)
    for r in source:
        item=lookup[r['id']]
        code=training_code(item)
        assert r['ok'] and sha(code)==r['code']
        slots=dimensions(code)
        if len(slots)<2:continue
        j=len(jobs)
        keys=rng.choice(min(4,len(slots)),size=1+j%2,replace=False)
        edit={int(k):float(slots[k][1]*np.exp((.12 if (j//2)%2 else .20)*(-1)**(j//4+p))) for p,k in enumerate(keys)}
        altered=prescribe(code,edit)
        assert 'np.float64(' not in altered and len(dimensions(altered))==len(slots)
        compile(altered,'<perturbed>','exec')
        assert altered!=code and ix.query(item)[1]==r['source']
        step=ix.CACHE/'neighbors'/r['id']/'train.step'
        assert digest(step)==item['step_sha256']
        jobs.append((dict(id=r['id'],images=item['images']),altered,True))
        if len(jobs)==24:break
    assert len(jobs)==24
    return jobs


def development():
    assert digest(OLD/'sealed.json')==read(OLD/'report.json')['seal']
    assert digest(MAN/'bench.jsonl')==read(RUN/'manifest_audit.json')['blind_manifest']
    photos=lines(MAN/'image_dev.jsonl')
    assert len(photos)==60 and all(r in lines(MAN/'bench.jsonl') for r in photos)
    hashes={s['id']:s['sha'] for s in read(OLD/'sealed.json')}
    jobs=[]
    for img in photos:
        name=OLD/'blind'/(img['id']+'.json')
        assert hashes[img['id']]==digest(name)
        data=read(name)
        key=data['three']
        code=data['codes'][key]
        assert sha(code)==data['visual'][key]['sha']
        jobs.append((img,code,key.startswith('neighbor') and bool(dimensions(code))))
    assert sum(job[2] for job in jobs)==36
    return jobs


def predict(out,jobs):
    bridge=cp.sandbox()
    def one(task):
        img,code,enabled=task
        p=out/'blind'/(img['id']+'.json')
        if not p.exists():
            result=fit(img,code,bridge) if enabled else dict(initial=sha(code),ok=True,changed=False,trials=[],code=code)
            pin(p,result)
        row=read(p)
        assert row['initial']==sha(code) and len(row['trials'])<=BUDGET
        assert row['changed']==(row['code']!=code)
        if row['changed']:assert any(z['sha']==sha(row['code']) and z['ok'] for z in row['trials'])
        return dict(id=img['id'],file=digest(p),changed=row['changed'],ok=row['ok'],count=len(row['trials']))
    with ThreadPoolExecutor(max_workers=8) as pool:rows=list(pool.map(one,jobs))
    pin(out/'sealed.json',rows)


def evaluate(out,jobs):
    from score_stage import p1
    fp=''.join(digest(p1.LEGACY/f) for f in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==read(BASE/'metrics/C.json')['scoring_implementation']
    rows=read(out/'sealed.json')
    assert [r['id'] for r in rows]==[img['id'] for img,c,en in jobs]
    if out==DEV:
        assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
        refs={v['id']:v for v in lines(MAN/'bench_refs.jsonl') if v['split']=='dev'}
        assert digest(OLD/'paired.json')==read(ROOT/'dev8_prior_audit/report.json')['paired']
        known={v['id']:v['metrics'][v['arm']] for v in read(OLD/'paired.json')}
        prev={v['id']:v['after'] for v in read(ROOT/'adjust_train/paired.json')}
        assert read(ROOT/'adjust_train/report.json')['timeouts']==0
    def pair(k):
        img,code,enabled=jobs[k]
        sid=img['id']
        rec=rows[k]
        p=out/'blind'/(sid+'.json')
        assert digest(p)==rec['file']
        answer=read(p)
        if out==WARM:
            step=ix.CACHE/'neighbors'/sid/'train.step'
            step_hash=read(step.parent/'checked.json')['step']
        else:
            step=Path(refs[sid]['step_path'])
            step_hash=refs[sid]['step_sha256']
        def score(text):
            dest=out/'scores'/(sha(fp+step_hash+text)+'.json')
            if not dest.exists():
                assert step_hash==digest(step)
                r=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+text+'\n```',
                            base64.b64encode(step.read_bytes()).decode())
                assert 0<=r[NORM]<=1.000001
                pin(dest,dict(**{a:r[a] for a in FIELDS},timeout=r.get('status')=='scoring_timeout'))
            return read(dest)
        if out==DEV:before=known[sid]
        elif rec['ok']:before=score(code)
        else:before=dict.fromkeys(FIELDS,0)
        after=score(answer['code']) if rec['changed'] else before
        return dict(id=sid,before=before,after=after)
    with ThreadPoolExecutor(max_workers=6) as pool:results=list(pool.map(pair,range(len(jobs))))
    pin(out/'paired.json',results)
    n=len(results)
    draws=np.random.default_rng(42).integers(n,size=(10000,n))
    def compare(old,now):
        a,b=np.array(old,float),np.array(now,float)
        delta=b-a
        return dict(before=float(a.mean()),after=float(b.mean()),delta=float(delta.mean()),
                 gain=int((delta>1.e-6).sum()),hurt=int((delta< -1.e-6).sum()),
                 ci95=np.quantile(delta[draws].mean(1),[.025,.975]).tolist())
    stats={a:compare([r['before'][a] for r in results],[r['after'][a] for r in results]) for a in FIELDS}
    valid=sum(r['ok'] for r in rows)
    timeouts=sum(bool(r[when].get('timeout')) for when in ('before','after') for r in results)
    good=stats[NORM]['ci95'][0]>0 and stats['valid_single']['delta']>=0 and timeouts==0
    previous=None
    if out==DEV:
        previous=compare([prev[r['id']][NORM] for r in results],[r['after'][NORM] for r in results])
        assert abs(previous['before']-read(ROOT/'adjust_train/report.json')['metrics'][NORM]['after'])<1.e-10
        passed=good and previous['delta']>0 and stats[NORM]['delta']>=.01 and stats['iou_scale_aligned']['delta']>=0
    else:passed=good and valid>=14 and stats[NORM]['delta']>=.03
    publish(out/'report.json',dict(n=n,metrics=stats,previous=previous,changed=sum(r['changed'] for r in rows),
       executable=valid,attempts=sum(r['count'] for r in rows),timeouts=timeouts,passed=passed,scoring=fp,
       protocol=digest(out/'protocol.json'),seal=digest(out/'sealed.json'),paired=digest(out/'paired.json')))


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    with (out/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'report.json').exists():return
        try:
            state(out,'setup')
            jobs=training() if out==WARM else development()
            files=[Path(f) for f in ('iter7_field.py','iter7_trial.py','size_slots.py','iter6_rgb.py')]
            pin(out/'protocol.json',dict(scripts={p.name:digest(p) for p in files},held=CHECK,max_renders=BUDGET,
              split='perturbed_train24' if out==WARM else 'dev60',seed=42,
              inputs=[[a['id'],sha(b),enabled] for a,b,enabled in jobs],
              gate='train: >=14 executable, +.030 all 24. dev: +.010 all 60, beat scalar, scale no loss. Both: lower95>0, no validity loss or timeout'))
            state(out,'geometry_fit')
            predict(out,jobs)
            state(out,'occt')
            evaluate(out,jobs)
            state(out,'completed')
        except Exception:
            state(out,'attention_required')
            raise


if __name__=='__main__':
    os.umask(0o077)
    os.nice(12)
    run(WARM)
    if read(WARM/'report.json')['passed']:
        assert all(digest(Path(k))==v for k,v in read(WARM/'protocol.json')['scripts'].items())
        run(DEV)

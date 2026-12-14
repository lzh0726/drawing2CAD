"""Does changing orientation BEFORE train-library search improve OCCT on Dev60?"""
import base64, os, fcntl, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from bench_manifest import RUN, MAN, lines, read, digest, publish
from iter11_pose import OUT as SCREEN, D, transform, ix
from iter2_library import admit, training_code
from iter2_joint import pin, sha, BASE, FIELDS, NORM
from iter2_bank import cp,visual
from iter9_selective import summary

I=RUN/'iteration2'
OUT=I/'axis_dev'


def state(phase,**extra):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**extra))


def choose(before,visuals):
    options=[k for k,r in visuals.items() if r['ok'] and r['reg']>=before['reg']-.015
             and r['value']>before['value']+.010]
    return max(options,key=lambda k:visuals[k]['value'],default='prior')


def prepare():
    screen=read(SCREEN/'report.json')
    check=read(SCREEN/'synthetic.json')
    assert screen['advance'] and check['passed'] and check['views']==192
    assert screen['seal']==digest(SCREEN/'shortlist.json') and screen['protocol']==digest(SCREEN/'protocol.json')
    proto=read(SCREEN/'protocol.json')
    assert proto['script']==check['model']==digest(Path('iter11_pose.py'))
    assert check['script']==digest(Path('test_iter11_pose.py'))
    assert proto['baseline']==digest(D/'sealed.json')==read(D/'report.json')['seal']
    assert proto['images']==digest(MAN/'image_dev.jsonl') and proto['source']==digest(ix.PARENT)
    inputs=lines(MAN/'image_dev.jsonl')
    records={e['id']:e['sha'] for e in read(D/'sealed.json')}
    assert len(inputs)==len(records)==60 and set(records)=={r['id'] for r in inputs}
    pin(OUT/'protocol.json',dict(screen=digest(SCREEN/'report.json'),check=digest(SCREEN/'synthetic.json'),
        scripts={f:digest(Path(f)) for f in ('iter11_occt.py','iter11_pose.py','iter2_bank.py','iter2_library.py')},
        baseline=proto['baseline'],gate=proto['gate'],primary=proto['primary'],seed=42,bootstrap=10000,
        controls='at most three eligible train shapes across 24 poses. Ignore identity duplicates. Execute in original sandbox.'))
    state('admit')
    pin(OUT/'shortlist.json',read(SCREEN/'shortlist.json'))
    if not (OUT/'admitted.json').exists():admit(inputs,OUT)
    near=read(OUT/'admitted.json')['neighbors']
    assert set(near)==set(records) and all(len(v)<=3 for v in near.values())
    assert not set(records).intersection(p['id'] for row in near.values() for p in row)
    assert not {ix.query(r)[1] for r in inputs}.intersection(p['key'] for row in near.values() for p in row)
    old=read(D/'admitted.json')['neighbors']
    hand=digest(OUT/'admitted.json')
    bridge=cp.sandbox()
    state('render')
    def one(img):
        i=img['id']
        source=D/'blind'/(i+'.json')
        assert records[i]==digest(source)
        b=read(source)
        ref=b['three']
        assert b['visual'][ref]['ok']
        path=OUT/'blind'/(i+'.json')
        if not path.exists():
            prior={p['id'] for p in old[i]}
            known={v['sha'] for v in b['visual'].values()}
            additions={}
            for j,p in enumerate(near[i]):
                code=training_code(p)
                angle=p['turn']
                if angle==0 and sha(code) in known:continue
                candidate=transform(code,angle) if angle else code
                v=visual(bridge,img,candidate)
                assert v['sha']==sha(candidate)
                additions['extra'+str(j)]=dict(v,source_sha=sha(code),program=candidate,turn=angle,novel=p['id'] not in prior)
            pick=choose(b['visual'][ref],additions)
            pin(path,dict(id=i,prior=ref,admission=hand,candidates=additions,selected=pick))
        r=read(path)
        assert r['admission']==hand and r['prior']==ref and r['id']==i
        assert r['selected']==choose(b['visual'][ref],r['candidates'])
        for k,m in r['candidates'].items():
            p=near[i][int(k[5:])]
            c=training_code(p)
            assert p['turn']==m['turn'] and m['source_sha']==sha(c)
            assert (transform(c,p['turn']) if p['turn'] else c)==m['program'] and m['sha']==sha(m['program'])
        return dict(id=i,hash=digest(path))
    with ThreadPoolExecutor(max_workers=6) as pool:
        pin(OUT/'sealed.json',dict(rows=list(pool.map(one,inputs)),protocol=digest(OUT/'protocol.json'),admission=hand))


def evaluate():
    from score_stage import p1
    seal=read(OUT/'sealed.json')
    assert seal['protocol']==digest(OUT/'protocol.json') and seal['admission']==digest(OUT/'admitted.json')
    assert all(digest(Path(k))==v for k,v in read(OUT/'protocol.json')['scripts'].items())
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    audit=read(I/'dev8_prior_audit/report.json')
    fp=''.join(digest(p1.LEGACY/k) for k in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert digest(D/'paired.json')==audit['paired'] and not audit['timeouts']
    assert fp==audit['scorer']==read(BASE/'metrics/C.json')['scoring_implementation']
    old={r['id']:r for r in read(D/'paired.json')}
    assert len(refs)==60 and set(old)==set(refs)=={r['id'] for r in seal['rows']}
    data={}
    tasks=[]
    for row in seal['rows']:
        i=row['id']
        f=OUT/'blind'/(i+'.json')
        assert digest(f)==row['hash']
        d=read(f)
        assert d['prior']==old[i]['arm']
        data[i]=d
        for k,v in d['candidates'].items():
            if v['ok']:tasks.append((i,k,v['program']))
    state('occt',n=len(tasks))
    def one(task):
        i,k,code=task
        ref=refs[i]
        output=OUT/'scores'/(sha(ref['step_sha256']+fp+code)+'.json')
        if not output.exists():
            step=Path(ref['step_path'])
            assert digest(step)==ref['step_sha256']
            m=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',base64.b64encode(step.read_bytes()).decode())
            assert 0<=m[NORM]<=1.000001
            pin(output,dict(**{f:m[f] for f in FIELDS},timeout=m.get('status')=='scoring_timeout'))
        return i,k,read(output)
    with ThreadPoolExecutor(max_workers=6) as pool:measured=list(pool.map(one,tasks))
    rows={}
    for i in sorted(refs):
        d=data[i]
        base=old[i]['metrics']
        prior=base[d['prior']]
        scores={k:r for q,k,r in measured if q==i}
        sel=d['selected']
        selected=prior if sel=='prior' else scores[sel]
        ceiling=max(v[NORM] for v in base.values())
        rows[i]=dict(old=prior,new=selected,before=ceiling,upper=max([ceiling]+[v[NORM] for v in scores.values()]),
           switched=sel!='prior',novel=sel!='prior' and d['candidates'][sel]['novel'],added=scores)
    pin(OUT/'paired.json',rows)
    stats={k:summary(*[np.array([v[arm][k] for v in rows.values()],float) for arm in ['old','new']]) for k in FIELDS}
    bound=summary(*[np.array([v[k] for v in rows.values()]) for k in ['before','upper']])
    assert all(abs(stats[k]['old']-read(D/'report.json')['methods']['three']['mean'][k])<1.e-9 for k in FIELDS)
    timeout=sum(s['timeout'] for i,k,s in measured)
    ok=stats[NORM]['delta']>=.01 and stats[NORM]['ci95'][0]>0 and not timeout
    passed=ok and all(stats[k]['delta']>=0 for k in ['iou_raw','iou_scale_aligned','valid_single'])
    pin(OUT/'report.json',dict(n=60,extra=sum(len(r['candidates']) for r in data.values()),valid=len(tasks),timeouts=timeout,
        metrics=stats,ceiling=bound,switches=sum(r['switched'] for r in rows.values()),novel=sum(r['novel'] for r in rows.values()),
        scoring=fp,passed=passed,seal=digest(OUT/'sealed.json'),protocol=digest(OUT/'protocol.json'),pairs=digest(OUT/'paired.json')))


if __name__=='__main__':
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                if not (OUT/'sealed.json').exists():prepare()
                evaluate()
                state('completed')
            except Exception:
                state('attention_required')
                raise

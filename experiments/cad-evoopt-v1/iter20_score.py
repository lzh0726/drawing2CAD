"""Paired OCCT confirmation. Read reference geometry only after both arms are sealed."""
import base64,fcntl,hashlib,os,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from bench_manifest import digest,read,lines,publish
from iter2_joint import BASE,FIELDS,NORM,pin,sha
from iter9_selective import summary
import iter20_abc as abc

ROOT=abc.ROOT
SELECT=ROOT/'select'
OUT=ROOT/'score'
PRIOR=ROOT.parent/'pose_agreement_val'
ARMS=('original','combined')
DATA_SHA='2c30fd4dd4f9b2656af7bed21c1053246b11a95bf87b2f19c08f4318ef9050fb'


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def decisions(ids):
    seal=read(SELECT/'sealed.json')
    assert digest(SELECT/'protocol.json')==seal['protocol']
    cfg=read(SELECT/'protocol.json')
    assert cfg['protocol']==abc.PROTOCOL and 'iter20_select.py' in cfg['scripts']
    assert all(digest(Path(f))==v for f,v in cfg['scripts'].items())
    assert len(seal['rows'])==512 and {r['id'] for r in seal['rows']}==ids
    answers={}
    for r in seal['rows']:
        i=r['id']
        path=SELECT/'blind'/(i+'.json')
        assert digest(path)==r['sha']
        choice=read(path)
        assert choice['id']==i
        answers[i]={}
        for arm in ARMS:
            c=choice[arm]
            code=c['code']
            assert sha(code)==c['sha'] and c['valid_single'] is bool(code.strip())
            assert c['valid_single'] or code==''
            answers[i][arm]=code
    return answers


def verify(p1):
    assert digest(abc.DATA/'report.json')==DATA_SHA
    ids,blind=abc.check()
    plan=read(ROOT/'protocol.json')
    assert plan['seed']==42 and plan['bootstraps']==10000
    pred=read(abc.OUT/'report.json')
    assert pred['status']=='completed' and pred['n']==512
    assert all(abc.sealed(s,ids,blind) and pred['sealed'][s]==digest(abc.OUT/s/'sealed.json') for s in 'ABC')
    near=ROOT/'neighbors'
    retrieved=read(near/'report.json')
    assert retrieved['status']=='completed' and retrieved['n']==512
    assert retrieved['seal']==digest(near/'sealed.json')
    answers=decisions(ids)
    fp=''.join(digest(p1.LEGACY/k) for k in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert digest(PRIOR/'report.json')==plan['old_validation']
    pilot=read(PRIOR/'report.json')
    assert pilot['n']==60 and not pilot['passed'] and pilot['timeouts']==0
    assert pilot['scoring']==fp==read(BASE/'metrics/C.json')['scoring_implementation']
    assert digest(PRIOR/'paired.json')==pilot['pairs'] and digest(PRIOR/'sealed.json')==pilot['seal']
    prior=read(PRIOR/'paired.json')
    assert len(prior)==60 and ids.isdisjoint(prior) and prior.keys()==read(PRIOR/'sealed.json')['choices'].keys()
    seal=digest(SELECT/'sealed.json')
    pin(OUT/'protocol.json',dict(plan=abc.PROTOCOL,data=DATA_SHA,predict=digest(abc.OUT/'report.json'),
        neighbors=digest(near/'report.json'),seal=seal,scoring=fp,old_validation=plan['old_validation'],
        scripts={f:digest(Path(f)) for f in ('iter20_score.py','iter9_selective.py','iter2_joint.py','score_stage.py')}))
    return answers,fp,prior,seal


def references(ids):
    path=abc.DATA/'refs.jsonl'
    assert digest(path)==read(abc.DATA/'report.json')['references']
    data=lines(path)
    assert len(data)==512 and {r['id'] for r in data}==ids
    folder=Path('/data/lzh/cache/cad_evoopt_v1/confirm512')
    for r in data:
        step=Path(r['step_path']).resolve()
        assert step.is_relative_to(folder) and digest(step)==r['step_sha256']
    return data


def score(p1,fp,ref,answers):
    i=ref['id']
    def measure(code):
        if not code:
            return dict({f:0 for f in FIELDS},timeout=False)
        key=sha(ref['step_sha256']+fp+code)
        dest=OUT/'scores'/i/(key+'.json')
        if not dest.exists():
            blob=Path(ref['step_path']).read_bytes()
            assert hashlib.sha256(blob).hexdigest()==ref['step_sha256']
            r=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',base64.b64encode(blob).decode())
            pin(dest,dict(**{f:r[f] for f in FIELDS},timeout=r.get('status')=='scoring_timeout'))
        m=read(dest)
        assert all(0<=m[f]<=1.000001 for f in FIELDS)
        assert not m['timeout'] or all(m[f]==0 for f in FIELDS if f!='valid_single')
        return m
    return i,{k:measure(answers[i][k]) for k in ARMS}


def compare(rows):
    ids=sorted(rows)
    metrics={f:summary(*(np.array([rows[i][k][f] for i in ids],float) for k in ARMS)) for f in FIELDS}
    timeouts=sum(any(r[k].get('timeout',False) for k in ARMS) for r in rows.values())
    passed=metrics[NORM]['delta']>=.010 and metrics[NORM]['ci95'][0]>0 and timeouts==0
    passed=passed and all(metrics[f]['delta']>=0 for f in ('iou_raw','iou_scale_aligned','valid_single'))
    return dict(n=len(ids),metrics=metrics,timeouts=timeouts,passed=bool(passed))


def run():
    from score_stage import p1
    answers,fp,prior,seal=verify(p1)
    refs=references(answers.keys())
    state('occt')
    rows={}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i,result in pool.map(lambda ref:score(p1,fp,ref,answers),refs):
            rows[i]=result
            if len(rows)%8==0:state('occt',len(rows))
    assert rows.keys()==answers.keys() and digest(SELECT/'sealed.json')==seal
    pin(OUT/'paired.json',rows)
    fresh=compare(rows)
    pooled=compare({**prior,**rows})
    assert fresh['n']==512 and pooled['n']==572
    pin(OUT/'report.json',dict(n=512,metrics=fresh['metrics'],timeouts=fresh['timeouts'],
        fresh_passed=fresh['passed'],pooled=pooled,passed=fresh['passed'] and pooled['passed'],
        scoring=fp,seal=seal,protocol=digest(OUT/'protocol.json'),pairs=digest(OUT/'paired.json'),
        changed=sum(r['original']!=r['combined'] for r in answers.values()),status='completed'))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('verify')
                run()
                state('completed',512)
            except Exception:
                state('attention_required')
                raise

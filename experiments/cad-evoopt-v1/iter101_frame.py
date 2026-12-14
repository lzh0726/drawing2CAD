"""Dev60. Transfer only the center and/or longest dimension from retrieval to a frozen generated answer."""
import os,fcntl,base64
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter
import numpy as np
from bench_manifest import read,lines,digest,MAN,RUN
from iter33_rank import m,PRIOR,GEO,DEV,family,summary
from iter2_joint import sha,pin,FIELDS,NORM,RAW,SCALE
import iter57_frame as frame
from score_stage import p1

OUT=m.I/'frame_transfer'
VOTE=m.I/'witness_vote/sealed.json'
ARMS=('same','center','length','both')


def inputs():
    assert digest(VOTE)=='38100bf8f6932935dfeb1578cde40100163c07bf6261e2b3b5ebbaae55de036b'
    assert digest(m.OUT/'sealed.json')=='ea7ccd4444207de5048a87a780d36ede530856a2471cc578df7998265a950564'
    assert digest(PRIOR/'sealed.json')=='4c29d7cf4c5f96b04b7f583fb23392dddfdc103598bf35d1f64eeac2222e90d5'
    v=read(VOTE)['decisions']
    d=read(m.OUT/'sealed.json')
    work,g,*_=m.inputs()
    assert g==d['groups'] and g.keys()==v.keys() and len(g)==60
    jobs={}
    for i,x in g.items():
        old=x['winner']
        y=v[i]['choices']['volume']
        assert v[i]['old']==old
        if family(old)=='model':
            names=[k for k in sorted(x['keys']) if family(k)=='retrieval']
            peer=max(names,key=lambda k:d['values'][x['keys'][k]]['reg'])
            answer=old
            group='original_generation'
        elif family(y)=='model':
            peer,answer,group=old,y,'retrieval_to_generation'
        else:continue
        j,k=x['keys'][peer],x['keys'][answer]
        assert work[j][0]==work[k][0]==i and sha(work[j][1])==j and sha(work[k][1])==k
        jobs[i]=dict(group=group,answer=answer,peer=peer,program=k,donor=j)
    assert Counter(t['group'] for t in jobs.values())=={'original_generation':16,'retrieval_to_generation':5}
    return jobs,work


def build(code,donor,bridge):
    c,d,v=frame.measured(bridge,code)
    u,g,_=frame.measured(bridge,donor)
    shift=float(np.max(abs(c-u))/d.max())
    ratio=float(g.max()/d.max())
    assert np.isfinite(ratio) and ratio>0
    codes={'same':code}
    outcomes={}
    for arm in ARMS[1:]:
        center=u if arm in ('center','both') and shift>1.e-5 else c
        scale=ratio if arm in ('length','both') and abs(ratio-1)>1.e-5 else 1.
        candidate=frame.reframe(code,c,center,scale)
        if candidate==code:
            outcomes[arm]='same'
        elif candidate not in codes.values():
            report=frame.execute(bridge,candidate)
            if not report:outcomes[arm]='invalid'
            elif (np.max(abs(report['center']-center))>.002*d.max()*scale or
                  np.max(abs(report['dimensions']-d*scale))>.002*d.max()*scale or
                  abs(report['volume']/v/scale**3-1)>.002):outcomes[arm]='frame'
            else:outcomes[arm]='validated'
        else:outcomes[arm]='validated'
        codes[arm]=candidate if outcomes[arm]=='validated' else code
    return dict(shift=shift,scale=ratio,codes=codes,outcomes=outcomes)


def seal(jobs,work):
    h=digest(OUT/'protocol.json')
    def one(i):
        file=OUT/'blind'/(i+'.json')
        t=jobs[i]
        if not file.exists():
            result=build(work[t['program']][1],work[t['donor']][1],p1.bridge)
            pin(file,dict(protocol=h,id=i,**result))
        entry=read(file)
        assert entry['protocol']==h and entry['id']==i and set(entry['codes'])==set(ARMS)
        assert sha(entry['codes']['same'])==t['program']
        return i,digest(file)
    with ThreadPoolExecutor(5) as pool:
        files={}
        for i,key in pool.map(one,sorted(jobs)):
            files[i]=key
            frame.state('construct',len(files))
    pin(OUT/'sealed.json',dict(files=files,protocol=h))


def evaluate(jobs,fp):
    lock=read(OUT/'sealed.json')
    assert lock['protocol']==digest(OUT/'protocol.json') and lock['files'].keys()==jobs.keys()
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    assert digest(PRIOR/'report.json')=='4bebe16ddba2affe8e99ba0fa87900b97c24d0ec91ba3eebd91940409cd5fc13'
    prev,dev=read(PRIOR/'report.json'),read(GEO/'report.json')
    assert fp==prev['scoring']==dev['scorer'] and not prev['timeouts'] and not dev['timeouts']
    assert digest(PRIOR/'paired.json')==prev['pairs'] and digest(DEV/'paired.json')==dev['pairs']
    incumbent={i:v['combined'] for i,v in read(PRIOR/'paired.json').items()}
    prior={r['id']:r['metrics'] for r in read(DEV/'paired.json')}
    assert incumbent.keys()==prior.keys()==refs.keys() and len(refs)==60
    def score(i):
        task=jobs[i]
        f=OUT/'blind'/(i+'.json')
        assert digest(f)==lock['files'][i]
        item=read(f)
        path=Path(refs[i]['step_path']).resolve()
        assert path==Path('/data/lzh/rsi/readonly_eval/splits/dev_steps')/(i+'.step')
        key=refs[i]['step_sha256']
        assert digest(path)==key
        truth=base64.b64encode(path.read_bytes()).decode()
        old=prior[i][task['answer']]
        assert old['valid_single']
        if task['group']=='original_generation':assert old==incumbent[i]
        def measure(code):
            if sha(code)==task['program']:return dict({k:old[k] for k in FIELDS},timeout=False)
            dst=OUT/'scores'/(sha(key+fp+code)+'.json')
            if not dst.exists():
                r=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',truth)
                timeout=r.get('status')=='scoring_timeout'
                pin(dst,dict({k:0 if timeout else r[k] for k in FIELDS},timeout=timeout))
            return read(dst)
        return i,dict(group=task['group'],outcomes=item['outcomes'],scale=item['scale'],shift=item['shift'],
                      values={k:measure(item['codes'][k]) for k in ARMS})
    pairs={}
    frame.state('occt')
    with ThreadPoolExecutor(4) as pool:
        for i,v in pool.map(score,sorted(jobs)):
            pairs[i]=v
            frame.state('occt',len(pairs))
    pin(OUT/'paired.json',pairs)
    results={}
    for group in ('original_generation','retrieval_to_generation'):
        ids=sorted(i for i in jobs if jobs[i]['group']==group)
        def values(k,field,subset):
            return np.array([pairs[i]['values'][k][field] if i in ids and k!='prior' else incumbent[i][field]
                             for i in (ids if subset else sorted(incumbent))],float)
        def table(before,subset):
            return {k:{f:summary(values(before,f,subset),values(k,f,subset)) for f in FIELDS} for k in ARMS}
        full=table('prior',False)
        assert abs(full['same'][NORM]['old']-.6955266195398547)<1.e-10
        counts={arm:dict(Counter(pairs[i]['outcomes'][arm] for i in ids)) for arm in ARMS[1:]}
        diff=np.array([pairs[i]['values']['both'][SCALE]-pairs[i]['values']['same'][SCALE] for i in ids])
        results[group]=dict(n=len(ids),full=full,subset_vs_generation=table('same',True),status=counts,
             max_scale_shift=float(abs(diff).max()),scale_changes_over_001=int((abs(diff)>.01).sum()))
    timeouts=sum(any(v['timeout'] for v in r['values'].values()) for r in pairs.values())
    main=results['original_generation']['full']['both']
    passed=not timeouts and main[NORM]['delta']>=.010 and main[NORM]['ci95'][0]>0 and all(main[f]['delta']>=0 for f in [RAW,SCALE,'valid_single'])
    pin(OUT/'report.json',dict(status='completed',n=60,groups=results,passed=bool(passed),timeouts=timeouts,
        scoring=fp,seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json'),protocol=lock['protocol']))


def run():
    frame.state('verify')
    jobs,work=inputs()
    fp=''.join(digest(p1.LEGACY/k) for k in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    pin(OUT/'protocol.json',dict(tasks=jobs,scorer=fp,scripts={k:digest(Path(k+'.py')) for k in
        ('iter101_frame','iter57_frame','iter33_measure','iter55_cut','iter9_selective')},
        primary='Dev60: 16 generation winners adopt registered nearest center and longest length, others unchanged.',
        secondary='Five switched answers only: use displaced retrieval winner for frame. Others unchanged.',
        controls='Original, only center, only length, both. Invalid transformations keep the untransformed answer.',
        gate='Primary Norm gain >=.010, lower95 positive, no loss Raw/Scale/validity, no timeouts.'))
    if not (OUT/'sealed.json').exists():seal(jobs,work)
    evaluate(jobs,fp)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.nice(14)
    os.umask(0o077)
    frame.OUT=OUT
    for k in ('blind','scores'):(OUT/k).mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                frame.state('completed',60)
            except Exception:
                frame.state('attention_required')
                raise

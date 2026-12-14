"""Dev-Mine, one pre-declared composition of global rank consensus and material removal."""
import os,fcntl,base64
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import iter66_mine as m
from iter66_mine import read,lines,digest,pin,summary,FIELDS,NORM,RAW,SCALE,sha

CUT=m.OUT
OUT=m.D/'consensus_cut'
PROTOCOL='69ce6f0a3fb5893981ddfda7312b1ff041fc244b3e9c0a42eade4aba5b54dae3'


def plan(inputs):
    pool=read(m.OLD/'sealed.json')['rows']
    fresh={}
    selected={}
    for i,(keys,cand) in inputs.items():
        row=pool[i]
        p=row['plans']
        assert p['current']==keys['current']
        k=p['kernel'] if p['kernel']==p['geometry'] else p['current']
        assert k==p['consensus']
        selected[i]=k
        if k in cand:continue
        f=m.OLD/'blind'/(i+'.json')
        assert digest(f)==row['file']
        v=read(f)['candidates'][k]
        assert sha(v['code'])==v['sha'] and v['source'] not in inputs
        fresh[i]=({'consensus':k},{k:v})
    assert len(fresh)==40 and sum(k!=inputs[i][0]['current'] for i,k in selected.items())==45
    return selected,fresh


def join(inputs,selected,fresh):
    m.state('prior')
    with (CUT/'lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH)
        r=read(CUT/'report.json')
        assert r['status']=='completed' and r['n']==200 and r['protocol']==PROTOCOL
        assert r['seal']==digest(CUT/'sealed.json') and r['pairs']==digest(CUT/'paired.json')
    for folder,expect in [(CUT,inputs),(OUT,fresh)]:
        sealed=read(folder/'sealed.json')
        assert sealed['protocol']==digest(folder/'protocol.json') and sealed['files'].keys()==expect.keys()
        for i,h in sealed['files'].items():
            f=folder/'blind'/(i+'.json')
            assert digest(f)==h
            a=read(f)
            assert a['id']==i and a['keys']==expect[i][0] and a['protocol']==sealed['protocol']
            assert a['answers'].keys()==expect[i][1].keys()
    pin(OUT/'joined.json',dict(keys=selected,prior=r['seal'],prior_report=digest(CUT/'report.json'),
        extra=digest(OUT/'sealed.json'),protocol=digest(OUT/'protocol.json')))
    return r


def evaluate(inputs,selected,fresh,r):
    from score_stage import p1
    fp=''.join(digest(p1.LEGACY/name) for name in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    earlier=read(m.OLD/'report.json')
    assert fp==r['scoring']==earlier['scoring']==read(m.BASE/'metrics/C.json')['scoring_implementation']
    assert earlier['pairs']==digest(m.OLD/'paired.json') and not earlier['timeouts']
    pool=read(m.OLD/'paired.json')
    prior=read(CUT/'paired.json')
    refs={x['id']:x for x in lines(m.SIM/'phase1_cases.jsonl') if x['split']=='dev_mine'}
    assert pool.keys()==prior.keys()==inputs.keys()==refs.keys()
    def one(i):
        k=selected[i]
        keys=inputs[i][0]
        a=prior[i]['current']
        c=pool[i]['arms']['consensus']
        assert c==pool[i]['scores'][k] and a['original']==pool[i]['scores'][keys['current']]
        if i not in fresh:
            old=prior[i]['current' if k==keys['current'] else 'base']
            assert c==old['original']
            after=old['cut']
        else:
            b=read(OUT/'blind'/(i+'.json'))['answers'][k]
            if not b['applied']:
                assert b['code']==fresh[i][1][k]['code']
                after=c
            else:
                ref=refs[i]
                path=Path(ref['step_path']).resolve()
                assert path.is_relative_to(Path('/data/lzh')) and 'holdout' not in path.parts and digest(path)==ref['step_sha256']
                dst=OUT/'scores'/(sha(ref['step_sha256']+fp+b['code'])+'.json')
                if not dst.exists():
                    enc=base64.b64encode(path.read_bytes()).decode()
                    result=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+b['code']+'\n```',enc)
                    timeout=result.get('status')=='scoring_timeout'
                    pin(dst,dict(**{t:0 if timeout else result[t] for t in FIELDS},timeout=timeout))
                after=read(dst)
        stable=k==keys['current']
        assert not stable or after==a['cut']
        return i,dict(original=a['original'],cut=a['cut'],consensus=c,stable_only=a['cut'] if stable else c,both=after)
    scores={}
    m.state('occt')
    with ThreadPoolExecutor(4) as pool_threads:
        for i,x in pool_threads.map(one,sorted(inputs)):
            scores[i]=x
            m.state('occt',len(scores))
    pin(OUT/'paired.json',scores)
    def column(arm,f):
        v=np.array([r[arm][f] for r in scores.values()],float)
        assert len(v)==200 and np.isfinite(v).all() and 0<=v.min()<=v.max()<=1.000001
        return v
    def change(x,y):return {f:summary(column(x,f),column(y,f)) for f in FIELDS}
    main={k:change('original',k) for k in ('cut','consensus','stable_only','both')}
    for f in FIELDS:
        assert abs(main['cut'][f]['new']-r['arms']['current']['metrics']['cut'][f]['new'])<1.e-10
        assert abs(main['consensus'][f]['new']-earlier['metrics']['consensus'][f]['new'])<1.e-10
    vs={k:change(k,'both') for k in ('cut','consensus','stable_only')}
    n_timeout=sum(any(a['timeout'] for a in row.values()) for row in scores.values())
    t=main['both']
    ok=t[NORM]['delta']>=.010 and t[NORM]['ci95'][0]>0 and not n_timeout and all(
        t[f]['delta']>=0 for f in (RAW,SCALE,'valid_single')) and all(vs[k][NORM]['delta']>0 for k in ('cut','consensus'))
    pin(OUT/'report.json',dict(status='completed',passed=bool(ok),n=200,extra=len(fresh),timeouts=n_timeout,
        scoring=fp,seal=digest(OUT/'joined.json'),pairs=digest(OUT/'paired.json'),protocol=digest(OUT/'protocol.json'),
        main=main,comparison=vs,occt_new=len(list((OUT/'scores').glob('*.json')))))


def run():
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    m.OUT=OUT
    m.state('verify')
    assert digest(CUT/'protocol.json')==PROTOCOL
    assert all(digest(Path(k+'.py'))==h for k,h in read(CUT/'protocol.json')['scripts'].items())
    photos,inputs=m.inputs()
    selected,fresh=plan(inputs)
    pin(OUT/'protocol.json',dict(n=200,script=digest(Path(__file__)),parent=PROTOCOL,source=m.SOURCE,
        main='Global first in both rankers, else previous choice. Then apply identical ungated validated cuts.',
        compare='No cuts, only cuts, consensus only, and cuts only when consensus retained previous winner.',
        gate='Norm gain >=.010 over original with lower95 positive and better than either component, Raw/Scale/single non-decreasing vs original, no timeouts. Dev-Mine exploratory only.'))
    if not (OUT/'sealed.json').exists():
        models=m.vote.predictors()
        m.vote.check(models)
        m.prepare(photos,fresh,models)
    r=join(inputs,selected,fresh)
    evaluate(inputs,selected,fresh,r)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(13)
    for k in ('blind','scores'):(OUT/k).mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                m.state('completed',200)
            except Exception:
                m.state('attention_required')
                raise

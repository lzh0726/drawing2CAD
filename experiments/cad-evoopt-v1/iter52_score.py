"""Supplement the sealed Dev-Mine pose pool with frozen OCCT scores."""
import base64
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from bench_manifest import RUN,SIM,read,lines,digest
from iter2_joint import BASE,FIELDS,NORM,RAW,SCALE,sha,pin
from iter21_gap import MINE,ORIG,load
from iter9_selective import summary

PLANS=('current','geometry','kernel','consensus','expanded')


def assess(out,state):
    assert out==RUN/'iteration2/pose_pool_mine'
    seal=read(out/'sealed.json')
    assert seal['protocol']==digest(out/'protocol.json') and len(seal['rows'])==200
    # Check all predictions before opening any reference scores.
    blind={}
    for i,item in seal['rows'].items():
        assert len(i)==36 and Path(i).name==i
        path=out/'blind'/(i+'.json')
        assert digest(path)==item['file']
        row=read(path)
        assert row['id']==i and row['protocol']==seal['protocol']
        assert set(item['plans'])==set(PLANS) and item['plans']['current']==row['current']
        assert set(item['plans'].values())<=row['candidates'].keys()
        assert all(sha(v['code'])==v['sha'] for v in row['candidates'].values())
        blind[i]=row

    from score_stage import p1
    fp=''.join(digest(p1.LEGACY/f) for f in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==read(BASE/'metrics/C.json')['scoring_implementation']==read(MINE/'report.json')['scoring']
    previous=load()
    refs={r['id']:r for r in lines(SIM/'phase1_cases.jsonl') if r['split']=='dev_mine'}
    order=[r['id'] for r in read(MINE/'sealed.json')['rows']]
    assert set(order)==refs.keys()==blind.keys() and len(order)==len(previous)==200
    scores={i:{} for i in order}
    jobs={}
    fixed=rotated=0
    for i,prior in zip(order,previous):
        old=read(MINE/'blind'/(i+'.json'))
        chosen=old['answer']['choice']
        expected=chosen if old['plans']['combined']=='rotated' else 'f'+str(old['plans']['combined'])
        assert blind[i]['current']==expected
        for k,v in blind[i]['candidates'].items():
            name=sha(refs[i]['step_sha256']+fp+v['code'])+'.json'
            if k in ('f0','f1','f2'):
                scores[i][k]=read(ORIG/'scores'/name)
                fixed+=1
            elif k==chosen:
                assert v['sha']==old['answer']['sha']
                scores[i][k]=read(MINE/'scores'/name)
                rotated+=1
            else:
                assert k in ('extra0','extra1','extra2')
                jobs[i,k]=(out/'scores'/name,v['code'])
        assert len(scores[i])==prior['n3']+int(prior['rotated'])
        assert scores[i][expected]==prior['selected']
        assert max(v[NORM] for v in scores[i].values())==prior['oracle'][NORM]
    assert (fixed,rotated,len(jobs))==(593,39,210)

    def score(key):
        path,code=jobs[key]
        if not path.exists():
            ref=refs[key[0]]
            step=Path(ref['step_path']).read_bytes()
            assert hashlib.sha256(step).hexdigest()==ref['step_sha256']
            m=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',base64.b64encode(step).decode())
            timeout=m.get('status')=='scoring_timeout'
            pin(path,dict(**{f:0 if timeout else m[f] for f in FIELDS},timeout=timeout))
        return key,read(path)

    state('occt',0)
    with ThreadPoolExecutor(4) as pool:
        for n,((i,k),m) in enumerate(pool.map(score,jobs),1):
            scores[i][k]=m
            state('occt',n)
    cases={}
    for i,prior in zip(order,previous):
        plans=seal['rows'][i]['plans']
        s=scores[i]
        assert s.keys()==blind[i]['candidates'].keys()
        assert all(0<=v[f]<=1.000001 for v in s.values() for f in FIELDS)
        a={k:s[j] for k,j in plans.items()}
        a['oracle_previous']=prior['oracle']
        a['oracle_all']=max([prior['oracle'],*s.values()],key=lambda v:v[NORM])
        cases[i]=dict(arms=a,scores=s)
    pin(out/'paired.json',cases)

    def column(k,f):
        return np.array([cases[i]['arms'][k][f] for i in sorted(order)],float)
    metrics={k:{f:summary(column('current',f),column(k,f)) for f in FIELDS}
             for k in (*PLANS,'oracle_previous','oracle_all')}
    ceiling=summary(column('oracle_previous',NORM),column('oracle_all',NORM))
    assert ceiling['losses']==0 and abs(metrics['current'][NORM]['old']-.7099937902443247)<1.e-9
    timeouts=sum(int(v['timeout']) for s in scores.values() for v in s.values())
    primary=metrics['expanded']
    passed=(not timeouts and primary[NORM]['delta']>=.010 and primary[NORM]['ci95'][0]>0
            and all(primary[f]['delta']>=0 for f in (RAW,SCALE,'valid_single')))
    changes={k:sum(r['plans'][k]!=r['plans']['current'] for r in seal['rows'].values()) for k in PLANS}
    pin(out/'report.json',dict(n=200,status='completed',passed=bool(passed),protocol=seal['protocol'],
        seal=digest(out/'sealed.json'),pairs=digest(out/'paired.json'),scoring=fp,timeouts=timeouts,
        candidates=fixed+rotated+len(jobs),fixed=fixed,rotated_cached=rotated,supplement=len(jobs),
        changes=changes,metrics=metrics,oracle_increment=ceiling,
        improvable=metrics['oracle_all'][NORM]['gains'],new_opportunities=ceiling['gains']))

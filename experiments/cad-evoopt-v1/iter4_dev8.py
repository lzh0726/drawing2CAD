"""Dev60 only: do more structural neighbors raise the ceiling and the frozen blind score?"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fcntl
import os
import time
import numpy as np

from bench_manifest import RUN, MAN, digest, read, lines, publish
from iter2_bank import OUT as BANK, cp, select, visual
from iter2_library import ix, training_code
from iter2_joint import NORM, FIELDS, BASE, pin
from score_final500 import p1, score, valid_metric

DEV = BANK/'dev'
OUT = RUN/'iteration2/dev8'
GATE = dict(norm=.010, lower95=0, oracle_gain=.025)


def state(phase):
    publish(OUT/'state.json',dict(pid=os.getpid(),phase=phase,at=time.time(),
            start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def prepare():
    manifest=lines(MAN/'image_dev.jsonl')
    short=read(DEV/'shortlist.json')
    old=read(DEV/'admitted.json')['neighbors']
    records={x['id']:x['sha'] for x in read(DEV/'sealed.json')}
    assert digest(DEV/'sealed.json')==read(DEV/'report.json')['seal']
    assert len(manifest)==len(short)==60 and {r['id'] for r in manifest}==old.keys()==short.keys()==records.keys()
    rgb={ix.query(r)[1] for r in manifest}
    catalog={q['id'] for q in lines(ix.PARENT)}
    assert not catalog.intersection(records)
    extra={}
    for i,r in short.items():
        assert len(r['options'])==8 and all(p['id'] in catalog and p['key'] not in rgb for p in r['options'])
        valid=[p for p in r['options'] if read(ix.CACHE/'neighbors'/p['id']/'checked.json')['status']=='valid']
        assert valid[:3]==old[i] and len(valid)>=3
        extra[i]=valid[3:]
    pin(OUT/'protocol.json',dict(gate=GATE,primary='frozen registered visual selection vs prior K3',
            scripts={f.name:digest(f) for f in (Path(__file__),Path('iter2_bank.py'),Path('score_final500.py'))},
            seal=digest(DEV/'sealed.json'),shortlist=digest(DEV/'shortlist.json'),source=digest(ix.PARENT),
            images=digest(MAN/'image_dev.jsonl'),bootstrap=10000,seed=42))
    state('blind')
    bridge=cp.sandbox()
    def one(img):
        i=img['id']
        src=DEV/'blind'/(i+'.json')
        assert digest(src)==records[i]
        b=read(src)
        old_keys=['joint','neighbor0','neighbor1','neighbor2']
        assert select(b['visual'],old_keys)==b['three']
        path=OUT/'blind'/(i+'.json')
        if not path.exists():
            new={f'neighbor{k}':visual(bridge,img,training_code(p)) for k,p in enumerate(extra[i],3)}
            winner=select({**b['visual'],**new},old_keys+list(new))
            pin(path,dict(id=i,added=new,winner=winner,old=b['three']))
        d=read(path)
        assert d['old']==b['three'] and d['winner']==select({**b['visual'],**d['added']},old_keys+sorted(d['added']))
        assert all(d['added'][f'neighbor{k}']['sha']==digest(ix.CACHE/'neighbors'/p['id']/'train.txt')
                   for k,p in enumerate(extra[i],3))
        return dict(id=i,sha=digest(path))
    with ThreadPoolExecutor(max_workers=8) as pool:
        pin(OUT/'sealed.json',list(pool.map(one,manifest)))
    return extra


def evaluate(extra):
    import score_final500 as scorer
    state('score')
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    prior={r['id']:r for r in read(DEV/'paired.json')}
    assert prior.keys()==refs.keys()==extra.keys()
    fp=''.join(digest(p1.LEGACY/q) for q in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==read(BASE/'metrics/C.json')['scoring_implementation']
    scorer.F=OUT
    rows={}
    requests=[]
    for r in read(OUT/'sealed.json'):
        i=r['id']
        path=OUT/'blind'/(i+'.json')
        assert digest(path)==r['sha']
        b=read(path)
        assert b['old']==prior[i]['arm']
        prev=prior[i]['metrics']
        rows[i]=dict(k3=b['old'],k8=b['winner'],oracle3=max(prev,key=lambda k:prev[k][NORM]),metrics=prev)
        for j,p in enumerate(extra[i],3):
            key=f'neighbor{j}'
            if b['added'][key]['ok']:requests.append((i,key,p))
    def one(job):
        i,key,p=job
        pred=dict(id=i+'_'+key,code=training_code(p),truncated=False,any_truncated=False,
                  total_prompt_tokens=0,total_completion_tokens=0)
        result=score(pred,refs[i],fp)
        assert valid_metric(result)
        return i,key,{k:result[k] for k in FIELDS},result['scoring_timeout']
    with ThreadPoolExecutor(max_workers=8) as pool:
        results=list(pool.map(one,requests))
    for i,key,r,_ in results:rows[i]['metrics'][key]=r
    for row in rows.values():
        row['oracle8']=max(row['metrics'],key=lambda k:row['metrics'][k][NORM])
    assert len(rows)==60
    def values(k,f=NORM):
        return np.array([rows[i]['metrics'][rows[i][k]][f] for i in sorted(rows)],float)
    boot=np.random.default_rng(42).integers(60,size=(10000,60))
    stats={}
    for k,ref in [('k3','k3'),('k8','k3'),('oracle3','oracle3'),('oracle8','oracle3')]:
        d=values(k)-values(ref)
        stats[k]=dict(mean={f:float(values(k,f).mean()) for f in FIELDS},delta=float(d.mean()),
           ci95=np.quantile(d[boot].mean(1),[.025,.975]).tolist(),gain=int((d>1e-6).sum()),
           hurt=int((d< -1e-6).sum()),switched=sum(r[k]!=r[ref] for r in rows.values()))
    for k,name in [('k3','three'),('oracle3','oracle')]:
        assert abs(stats[k]['mean'][NORM]-read(DEV/'report.json')['methods'][name]['mean'][NORM])<1e-10
    timeouts=sum(t for i,k,r,t in results)
    passed=(stats['k8']['delta']>=GATE['norm'] and stats['k8']['ci95'][0]>0 and not timeouts
            and stats['k8']['mean']['valid_single']>=stats['k3']['mean']['valid_single'])
    pin(OUT/'paired.json',rows)
    pin(OUT/'report.json',dict(n=60,added=sum(map(len,extra.values())),scored=len(results),timeouts=timeouts,
       methods=stats,pass_gate=passed,ceiling_promising=stats['oracle8']['delta']>=GATE['oracle_gain'],
       scorer=fp,seal=digest(OUT/'sealed.json'),protocol=digest(OUT/'protocol.json')))
    state('completed')


if __name__=='__main__':
    os.umask(0o077)
    os.nice(10)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:evaluate(prepare())
            except Exception:
                state('attention_required')
                raise

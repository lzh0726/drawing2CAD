"""Dev60 ranking-only control. Freeze all choices before opening any paired audit scores."""
import fcntl
import os
import sys
import subprocess
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path

import numpy as np
import no_retrieval_mass as mass
from bench_manifest import MAN,RUN,digest,lines,publish,read
from iter2_joint import NORM,RAW,FIELDS,pin,sha

SRC=mass.SOURCE
OUT=RUN/'no_retrieval/dev_material_rank_v1'


def predict():
    manifest=MAN/'image_dev.jsonl'
    rows=lines(manifest)
    old=read(SRC/'sealed.json')
    assert len(rows)==60 and {q['id'] for q in rows}==set(old['rows'])
    assert digest(SRC/'protocol.json')==old['protocol'] and read(SRC/'protocol.json')['retrieval'] is False
    hints,shuffled,model=mass.hints(rows)
    mass.OUT=OUT
    bridge=mass.sandbox()
    pin(OUT/'protocol.json',dict(dataset='Dev-Evolve 60',retrieval=False,weights=model,rows=digest(manifest),
        input_seal=digest(SRC/'sealed.json'),primary='guarded vs unmodified fork winner, no program edits',
        test='soft occupancy gain > .03, preserve silhouette and combined score to .01; OCCT Norm +.01 and Raw no loss',
        scripts={s:digest(Path(s)) for s in ('no_retrieval_rank.py','no_retrieval_mass.py','no_retrieval_material.py','iter32_grid.py')}))
    protocol=digest(OUT/'protocol.json')
    def one(j):
        q=rows[j]
        i=q['id']
        src=SRC/'blind'/(i+'.json')
        assert digest(src)==old['rows'][i] and set(q)=={'id','images'}
        dest=OUT/'blind'/src.name
        if not dest.exists():
            a=read(src)
            pool=a['pool']
            pre=a['arms']['guarded']
            cache={}
            obs={}
            span=float(mass.cp.image_boxes(q['images'])[:,2:].max())
            for k,p in pool.items():
                h=sha(p['code'])
                assert h==p['sha']
                if h not in cache:
                    v=mass.grid(bridge,p,span/p['span'])
                    cache[h]=None if v is None else [mass.overlap(v,hints[j]),mass.overlap(v,shuffled[j])]
                if cache[h] is not None:obs[k]=cache[h]
            choices={'incumbent':pre}
            for arm,column in [('material',0),('shuffled',1),('guarded',0),('guard_shuffled',1)]:
                allow=[pre]
                if pre in obs:
                    for k in obs:
                        if arm.startswith('guard') and (obs[k][column]<=obs[pre][column]+.03 or
                            any(pool[k][s]<pool[pre][s]-.01 for s in ('reg','score'))):continue
                        allow.append(k)
                    choices[arm]=max(allow,key=lambda k:obs[k][column])
                else:choices[arm]=pre
            pin(dest,dict(id=i,protocol=protocol,arms=choices,scores=obs,total=len(pool)))
        assert read(dest)['protocol']==protocol
        return i,digest(dest)
    locked={}
    with ThreadPoolExecutor(7) as ex:
        for f in as_completed([ex.submit(one,j) for j in range(60)]):
            i,h=f.result()
            locked[i]=h
            publish(OUT/'progress.json',dict(phase='predict',n=len(locked)))
    pin(OUT/'sealed.json',dict(protocol=protocol,rows=locked))


def score():
    seal=read(OUT/'sealed.json')
    assert len(seal['rows'])==60 and seal['protocol']==digest(OUT/'protocol.json')
    parent=read(SRC/'summary.json')
    assert digest(SRC/'sealed.json')==read(OUT/'protocol.json')['input_seal']==parent['seal']
    assert digest(SRC/'paired.json')==parent['results_sha256']
    pairs=read(SRC/'paired.json')
    assert set(pairs)==set(seal['rows'])
    rows={}
    for i,h in sorted(seal['rows'].items()):
        dest=OUT/'blind'/(i+'.json')
        assert digest(dest)==h
        rows[i]=read(dest)
        assert rows[i]['protocol']==seal['protocol'] and rows[i]['total']==len(pairs[i])
    boot=np.random.default_rng(42).integers(60,size=(10000,60))
    out={}
    def arr(arm,field):
        return np.array([pairs[i][v['arms'][arm]][field] for i,v in rows.items()],float)
    base=arr('incumbent',NORM)
    assert abs(base.mean()-parent['arms']['guarded'][NORM])<1e-8
    for arm in next(iter(rows.values()))['arms']:
        d=arr(arm,NORM)-base
        out[arm]=dict(**{f:float(arr(arm,f).mean()) for f in FIELDS},delta=float(d.mean()),
            ci95=np.quantile(d[boot].mean(1),[.025,.975]).tolist(),timeouts=int(arr(arm,'timeout').sum()),
            changed=sum(v['arms'][arm]!=v['arms']['incumbent'] for v in rows.values()),
            gain=int((d>1e-6).sum()),hurt=int((d< -1e-6).sum()),high_hurt=int(((base>=.78)&(d<-.08)).sum()))
    a=out['guarded']
    pin(OUT/'summary.json',dict(n=60,arms=out,primary_pass=a['delta']>=.01 and a[RAW]>=out['incumbent'][RAW]
        and a['valid_single']==1 and not a['timeouts'],seal=digest(OUT/'sealed.json'),parent_scores=digest(SRC/'paired.json'),
        candidates=sum(q['total'] for q in rows.values()),measured=sum(len(q['scores']) for q in rows.values()),
        oracle_diagnostic=float(np.mean([max(v[NORM] for v in p.values()) for p in pairs.values()]))))
    publish(OUT/'progress.json',dict(phase='complete',n=60))


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    OUT.mkdir(parents=True,exist_ok=True)
    if sys.argv[1:]==['score']:score()
    else:
        with (OUT/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (OUT/'sealed.json').exists():predict()
            subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'score'],check=True)

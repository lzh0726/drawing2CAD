"""Development only. Compare executable training neighbors against frozen C and joint C; references only after sealing."""
import base64
import os
import fcntl
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from bench_manifest import RUN, MAN, SIM, digest, read, lines, publish
from iter2_joint import BASE, FIELDS, NORM, pin, sha
from iter2_rank import cp, registered
from iter2_wire import wire_score
from iter2_retrieval import POOL

I=RUN/'iteration2'
OUT=I/'transfer'
T=Path('/data/lzh/datasets/zero_to_cad')
ARM=('base','joint','nearest')


def pool():
    audit=read(SIM/'split_audit.json')
    assert audit['status']=='passed' and not any(audit['intersections'].values())
    assert digest(SIM/'pool_candidates.jsonl')==audit['pool_candidates_sha256']
    report=read(I/'nearest/report.json')
    assert report['pass_for_broad_fit'] and report['protocol']['pool']==digest(POOL)
    train={r['id']:r for r in lines(SIM/'pool_candidates.jsonl')}
    assert all(x['id'] in train and x['reference_status']=='valid' for x in lines(POOL))
    subset={x['id'] for x in lines(POOL)}
    test=lines(MAN/'image_dev.jsonl')
    ids={r['id'] for r in test}
    assert len(test)==len(ids)==60 and not ids.intersection(train)
    priors={r['id']:r['nearest'][0] for r in report['cases']}
    assert set(priors)==ids and {x['id'] for x in priors.values()}<=subset
    return test,{i:train[priors[i]['id']] for i in ids}


def retrieve(item):
    p=(T/item['shard']).resolve()
    assert p.is_relative_to(T/'data/train')
    df=pq.read_table(p,columns=['uuid','cadquery_file'],use_threads=False)
    k=item['row']
    assert df.column(0)[k].as_py()==item['id']
    return df.column(1)[k].as_py().decode()


def run():
    test,neighbors=pool()
    base={x['id']:x for x in read(BASE/'C/sealed.json')['rows']}
    joint={x['id']:x for x in read(I/'joint_after_B/dev/sealed.json')}
    assert digest(BASE/'C/sealed.json')==read(BASE/'metrics/C.json')['sealed_sha256']
    assert digest(I/'joint_after_B/dev/sealed.json')==read(I/'joint_after_B/dev/report.json')['seal']
    protocol=dict(script=digest(Path(__file__)),pool=digest(POOL),nearest=digest(I/'nearest/report.json'),
                  dev=digest(MAN/'image_dev.jsonl'),N=60,seed=42,
                  main='replace C with unedited training neighbor on registered gain > .01 and silhouette loss <= .015',
                  rule='.4*registered silhouette + .6*registered edge affinity',
                  goal='pursue fit on oracle gap >= .02; pursue combination on selected gain >= .005')
    pin(OUT/'protocol.json',protocol)
    bridge=cp.sandbox()
    def render(img):
        sid=img['id']
        blind=OUT/'blind'/(sid+'.json')
        if blind.exists():return read(blind)
        path=I/'joint_after_B/dev/blind'/(sid+'.json')
        assert digest(path)==joint[sid]['sha']
        codes=dict(base=base[sid]['code'],joint=read(path)['code'],nearest=retrieve(neighbors[sid]))
        vals={}
        for key,code in codes.items():
            m=bridge.sandbox_run(dict(exec_render=True,code=code,render_views=True,audit_projection=True,cand_timeout=90),timeout=135)
            ok=bool(m.get('ok') and m['report']['valid_single'])
            if not ok:
                assert key=='nearest'
                vals[key]=dict(ok=False,sha=sha(code),reg=0,wire=0,value=-1)
                continue
            images=[base64.b64decode(v) for v in m['pngs_b64']]
            boxes=m['report']['boxes']
            reg=registered(img['images'],images,boxes)['reg']
            wire=wire_score(img['images'],images,boxes)
            vals[key]=dict(ok=True,sha=sha(code),reg=reg,wire=wire,value=.4*reg+.6*wire)
        def choose(keys):
            b=vals['base']
            choices=[k for k in keys if vals[k]['ok'] and vals[k]['value']>b['value']+.01 and vals[k]['reg']>=b['reg']-.015]
            return max(choices,key=lambda k:vals[k]['value']) if choices else 'base'
        r=dict(id=sid,analog=neighbors[sid]['id'],metrics=vals,
               transfer=choose(['nearest']),coupled=choose(['joint']),combined=choose(['joint','nearest']))
        publish(blind,r)
        return r
    with ThreadPoolExecutor(max_workers=16) as ex:
        rows=list(ex.map(render,test))
    pin(OUT/'sealed.json',rows)
    score(rows,neighbors)


def score(rows,neighbors):
    from score_stage import p1
    assert read(OUT/'sealed.json')==rows and len(rows)==60
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    controls={k:{r['id']:r for r in read(p) if r['id'] in refs} for k,p in [
        ('base',BASE/'metrics/C_cases.json'),('joint',I/'joint_after_B/dev/metrics.json')]}
    def evaluate(row):
        i=row['id']
        m=neighbors[i]
        assert row['analog']==m['id'] and m['id'] not in refs
        p=OUT/'scores'/(i+'.json')
        if not p.exists():
            ref=Path(refs[i]['step_path'])
            assert digest(ref)==refs[i]['step_sha256']
            code=retrieve(m)
            assert sha(code)==row['metrics']['nearest']['sha']
            result=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',base64.b64encode(ref.read_bytes()).decode())
            publish(p,dict(**{k:result[k] for k in FIELDS},timeout=result.get('status')=='scoring_timeout'))
        arms=dict(nearest=read(p))
        for k in ('base','joint'):
            x=controls[k][i]
            assert x['code_sha256']==row['metrics'][k]['sha']
            arms[k]={f:x[f] for f in FIELDS}
        return arms
    with ThreadPoolExecutor(max_workers=12) as ex:
        metrics=list(ex.map(evaluate,rows))
    idx=np.random.default_rng(42).integers(60,size=(10000,60))
    out={}
    for key in (*ARM,'transfer','coupled','combined','oracle_base_nearest','oracle_all'):
        if key.startswith('oracle'):
            keys=ARM if key=='oracle_all' else ('base','nearest')
            picked=[max(keys,key=lambda k:m[k][NORM]) for m in metrics]
        else:
            picked=[r.get(key,key) for r in rows]
        a=[m[k] for m,k in zip(metrics,picked)]
        d=np.array([x[NORM]-m['base'][NORM] for x,m in zip(a,metrics)])
        out[key]=dict(mean={k:float(np.mean([x[k] for x in a])) for k in FIELDS},count={k:picked.count(k) for k in ARM},
                      gain=int(sum(d>1e-6)),hurt=int(sum(d< -1e-6)),delta=float(d.mean()),
                      ci95=np.quantile(d[idx].mean(1),[.025,.975]).tolist())
    publish(OUT/'report.json',dict(provenance=digest(OUT/'sealed.json'),n=len(rows),
                                  timeouts=sum(m['nearest']['timeout'] for m in metrics),methods=out))


if __name__=='__main__':
    os.umask(0o077)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()

"""One paired confirmation on validation, without opening the final test split."""
from pathlib import Path
import base64, os, fcntl, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from bench_manifest import RUN, SIM, MAN, lines, digest, read, publish
from iter9_neighbors import models, DEV, I, ix, pin, sha, rank, training_code, choose, FIELDS, NORM, BASE
from iter10_disagreement import OUT as PILOT, summary, CUT
from iter8_material import shape, meshes

OUT=I/'rank_disagreement_val'
V=DEV.parent/'val'


def state(phase):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def inputs():
    pilot=read(PILOT/'report.json')
    assert pilot['passed'] and pilot['threshold']==CUT==.20
    assert pilot['script']==digest(Path('iter10_disagreement.py'))
    assert digest(V/'sealed.json')==read(V/'report.json')['seal']
    src=read(V.parent/'protocol.json')
    assert digest(V.parent/'protocol.json')==read(V/'report.json')['protocol']
    assert all(digest(Path(k))==v for k,v in src['inputs'].items())
    assert digest(ix.ROOT/'index.json')==src['bank'] and digest(ix.PARENT)==src['parent']
    audit=read(SIM/'split_audit.json')
    assert audit['status']=='passed' and not any(audit['intersections'].values())
    assert audit['pool_candidates_sha256']==src['parent']
    assert digest(MAN/'bench.jsonl')==read(RUN/'manifest_audit.json')['blind_manifest']
    val=lines(MAN/'image_val.jsonl')
    assert all(v in lines(MAN/'bench.jsonl') for v in val)
    models_by_mode,median=models()
    pin(OUT/'protocol.json',dict(scripts={s:digest(Path(s)) for s in ['iter10_val.py','iter9_neighbors.py',
        'iter8_rank.py','iter8_material.py','iter5_rank.py','iter3_fill_candidates.py']},
        previous=digest(V/'sealed.json'),evidence=digest(PILOT/'report.json'),population=digest(MAN/'image_val.jsonl'),
        candidates=digest(V/'admitted.json'),baseline=digest(V/'report.json'),model=digest(rank.OUT/'matched.npz'),
        rule='Only if original retrieved, and executable neighbors OCCT fill range >=.20, use argmax matched over valid triple.',
        scope='60 validation IDs. Single primary comparison vs current, no threshold sweep.',
        gate='Norm gain >=.01 with lower95 >0 and no loss of validity, Scale or Raw, no timeout'))
    photos={v['id']:ix.query(v) for v in val}
    peer=read(V/'admitted.json')['neighbors']
    assert len(val)==len(photos)==len(peer)==60 and set(photos)==set(peer)
    parents=lines(ix.PARENT)
    assert not set(photos).intersection(r['id'] for r in parents)
    assert not set(photos).intersection(read(DEV/'admitted.json')['neighbors'])
    jobs={}
    orders={}
    for e in read(V/'sealed.json'):
        i=e['id']
        f=V/'blind'/(i+'.json')
        assert digest(f)==e['sha'] and len(peer[i])==3
        b=read(f)
        winner=b['three']
        ok={}
        if winner.startswith('neighbor'):
            for j,entry in enumerate(peer[i]):
                k='neighbor'+str(j)
                if not b['visual'][k]['ok']:continue
                h=b['visual'][k]['sha']
                code=training_code(entry)
                assert sha(code)==h==sha(b['codes'][k])
                jobs[h]=code
                ok[k]=h
            assert winner in ok
        orders[i]=dict(before=winner,valid=ok)
    assert set(orders)==set(photos)
    return parents,photos,peer,orders,jobs,median,models_by_mode['matched']


def select():
    parents,photos,peer,orders,jobs,median,model=inputs()
    state('candidate_geometry')
    import iter3_fill_candidates as fill
    fill.OUT=OUT/'measure'
    with ThreadPoolExecutor(max_workers=4) as pool:
        material=dict(zip(jobs,pool.map(fill.measure,jobs.items())))
    assert all(m['ok'] and m['sha']==h for h,m in material.items())
    ids=[]
    for i,row in orders.items():
        v=[material[h]['fill'] for h in row['valid'].values()]
        row.update(high=len(v)>1 and float(np.ptp(v))>=CUT,after=row['before'])
        if row['high']:ids.append(i)
    state('blind_selection')
    if ids:
        wanted={t['id']:t['key'] for i in ids for t in peer[i]}
        assert not set(wanted.values()).intersection(x[1] for x in photos.values())
        take=[j for j,x in enumerate(parents) if x['id'] in wanted]
        g={parents[j]['id']:shape(blob) for j,blob in meshes(parents,take)}
        assets={}
        for part in read(ix.ROOT/'index.json'):
            f=ix.path(part['shard'])
            assert digest(f)==part['sha']
            with np.load(f,allow_pickle=False) as db:
                keep=[(j,s) for j,s in enumerate(db['ids'].tolist()) if s in wanted]
                if not keep:continue
                desc,keys=db['desc'],db['keys']
                for j,s in keep:
                    assert wanted[s]==keys[j]
                    assets[s]=desc[j].copy()
        assert assets.keys()==g.keys()==wanted.keys()
        imgs=np.stack([np.stack([photos[i][0],*[assets[t['id']] for t in peer[i]]]) for i in ids])
        vis,agree=rank.extract(imgs.reshape(-1,3,8192),np.arange(len(ids)*4).reshape(-1,4))
        props=np.array([[g[t['id']] or median for t in peer[i]] for i in ids])
        est=rank.base.predict(rank.design(vis,props,agree,'matched'),model)
        assert np.isfinite(est).all()
        for i,s in zip(ids,est):
            r=orders[i]
            r['after']=choose(r['before'],r['valid'],s)
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),orders=orders))


def evaluate():
    from score_stage import p1
    seal=read(OUT/'sealed.json')
    assert digest(OUT/'protocol.json')==seal['protocol']
    proto=read(OUT/'protocol.json')
    assert proto['previous']==digest(V/'sealed.json') and all(digest(Path(k))==v for k,v in proto['scripts'].items())
    assert proto['baseline']==digest(V/'report.json')
    fp=''.join(digest(p1.LEGACY/k) for k in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==read(BASE/'metrics/C.json')['scoring_implementation']
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='val'}
    old={r['id']:r for r in read(V/'paired.json')}
    orders=seal['orders']
    assert len(refs)==60 and refs.keys()==old.keys()==orders.keys()
    expected={e['id']:e['sha'] for e in read(V/'sealed.json')}
    def assess(i):
        a=orders[i]
        assert a['before']==old[i]['arm']
        baseline=old[i]['metrics'][a['before']]
        if a['before']==a['after']:return baseline,baseline
        assert a['high'] and a['before'].startswith('neighbor')
        path=V/'blind'/(i+'.json')
        assert digest(path)==expected[i]
        code=read(path)['codes'][a['after']]
        assert sha(code)==a['valid'][a['after']]
        ref=refs[i]
        dst=OUT/'scores'/(sha(ref['step_sha256']+fp+code)+'.json')
        if not dst.exists():
            step=Path(ref['step_path'])
            assert digest(step)==ref['step_sha256']
            m=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',base64.b64encode(step.read_bytes()).decode())
            assert 0<=m[NORM]<=1.000001
            pin(dst,dict(**{k:m[k] for k in FIELDS},timeout=m.get('status')=='scoring_timeout'))
        return baseline,read(dst)
    ids=sorted(orders)
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(assess,ids))
    stats={k:summary(*[np.array([row[j][k] for row in rows],float) for j in (0,1)]) for k in FIELDS}
    prior=read(V/'report.json')['methods']['three']
    assert prior['timeouts']==0 and all(abs(stats[k]['old']-prior['mean'][k])<1.e-10 for k in FIELDS)
    timeouts=sum(bool(r[1].get('timeout')) for r in rows)
    s=stats[NORM]
    passed=(s['delta']>=.01 and s['ci95'][0]>0 and not timeouts and
            all(stats[k]['delta']>=0 for k in ['valid_single','iou_raw','iou_scale_aligned']))
    pin(OUT/'paired.json',dict(zip(ids,rows)))
    pin(OUT/'report.json',dict(n=60,metrics=stats,switched=sum(a['before']!=a['after'] for a in orders.values()),
         high_eligible=sum(a['high'] for a in orders.values()),passed=passed,timeouts=timeouts,scoring=fp,
         seal=digest(OUT/'sealed.json'),protocol=seal['protocol'],paired=digest(OUT/'paired.json'),baseline=digest(V/'paired.json')))


if __name__=='__main__':
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('prepare')
                if not (OUT/'sealed.json').exists():select()
                state('occt')
                evaluate()
                state('completed')
            except Exception:
                state('attention_required')
                raise

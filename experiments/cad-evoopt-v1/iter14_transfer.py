"""Evaluate the single locked ranker on the two development sets in order."""
import os, fcntl
from pathlib import Path
import numpy as np
from bench_manifest import SIM, MAN, digest, lines, read
from iter8_material import SRC, DEV, I, ix, training_code, OUT as BANK
from iter2_joint import pin, sha, BASE, NORM, FIELDS
import iter9_neighbors as prev
import iter14_rank as fit

OUT=I/'hull_volume_transfer'


def model():
    report=read(fit.OUT/'report.json')
    assert report['passed'] and report['seal']==digest(fit.OUT/'sealed.json')
    lock=read(fit.OUT/'sealed.json')
    proto=read(fit.OUT/'protocol.json')
    assert report['protocol']==lock['protocol']==digest(fit.OUT/'protocol.json')
    assert all(digest(Path(k))==v for k,v in proto['scripts'].items())
    weights={}
    for k in ['estimator','both']:
        p=fit.OUT/(k+'.npz')
        assert lock['weights'][k]==digest(p)
        with np.load(p,allow_pickle=False) as db:weights[k]=dict(db)
    return weights


def data(src):
    audit=read(SIM/'split_audit.json')
    assert audit['status']=='passed' and not any(audit['intersections'].values())
    assert digest(ix.PARENT)==audit['pool_candidates_sha256']
    if src==SRC:
        p=SIM/'phase1_cases.jsonl'
        assert digest(p)==audit['phase1_cases_sha256']
        rows=[r for r in lines(p) if r['split']=='dev_mine']
    else:
        p=MAN/'image_dev.jsonl'
        assert digest(p)==read(prev.OUT/'protocol.json')['photos']
        rows=lines(p)
    peers=read(src/'admitted.json')['neighbors']
    assert digest(src/'admitted.json')==read(BANK/'protocol.json')['sources'][int(src==SRC)]
    queries={r['id']:ix.query(r) for r in rows}
    ids=sorted(queries)
    assert len(ids)==(200 if src==SRC else 60) and set(ids)==peers.keys()
    assert not set(ids).intersection(q['id'] for q in lines(ix.PARENT))
    wanted={s['id']:s['key'] for group in peers.values() for s in group}
    assert not {v[1] for v in queries.values()}.intersection(wanted.values())
    desc={}
    for part in read(ix.ROOT/'index.json'):
        file=ix.path(part['shard'])
        assert digest(file)==part['sha']
        with np.load(file,allow_pickle=False) as db:
            keep=[(j,u) for j,u in enumerate(db['ids'].tolist()) if u in wanted]
            if not keep:continue
            x,h=db['desc'],db['keys']
            for j,u in keep:
                assert wanted[u]==h[j]
                desc[u]=x[j].copy()
    assert desc.keys()==wanted.keys() and all(len(r)==3 for r in peers.values())
    images=np.stack([np.stack([queries[i][0],*[desc[t['id']] for t in peers[i]]]) for i in ids])
    return ids,peers,images.reshape(-1,3,8192)


def select(src,prior,dest):
    models=model()
    old,median=prev.models()
    ids,peers,images=data(src)
    assert digest(BANK/'retrieved.json')==read(BANK/'report.json')['retrieved']
    geo=read(BANK/'retrieved.json')
    g=np.array([[geo[t['id']] or median for t in peers[i]] for i in ids])
    a=np.arange(len(images)).reshape(-1,4)
    vis,agree=fit.rank.extract(images,a)
    x=fit.rank.design(vis,g,agree,'matched')
    z=fit.volume.predict(images,models['estimator'])
    e=fit.extra_features(images,a,g,z)
    pred=fit.rank.base.predict(fit.augment(x,e,'both'),models['both'])
    replay=fit.rank.base.predict(x,old['matched'])
    assert np.isfinite(pred).all() and np.isfinite(replay).all()
    assert read(src/'report.json')['seal']==digest(src/'sealed.json')
    assert read(prior/'report.json')['seal']==digest(prior/'sealed.json')
    base=read(prior/'sealed.json')
    hashes={r['id']:r['sha'] for r in read(src/'sealed.json')}
    assert set(ids)==hashes.keys()==base.keys()
    chosen={}
    for j,i in enumerate(ids):
        p=src/'blind'/(i+'.json')
        assert digest(p)==hashes[i]
        orig=read(p)
        if src==SRC:
            ok=[k for k,t in enumerate(orig['candidates']) if t['ok']]
            def pick(v):return max(ok,key=lambda k:v[j,k],default=None)
        else:
            ok=['neighbor'+str(k) for k in range(3) if orig['visual']['neighbor'+str(k)]['ok']]
            def pick(v):return prev.choose(orig['three'],ok,v[j])
        assert pick(replay)==base[i]['matched']
        chosen[i]=dict(before=base[i]['matched'],after=pick(pred),initial=base[i]['original'])
    pin(dest/'sealed.json',chosen)


def evaluate(src,prior,dest):
    choices=read(dest/'sealed.json')
    fp=read(BASE/'metrics/C.json')['scoring_implementation']
    past=read(prior/'report.json')
    assert fp==past['scorer']
    if src==SRC:
        assert read(src/'report.json')['scoring']==fp and not read(src/'report.json')['timeouts']
        refs={q['id']:q['step_sha256'] for q in lines(SIM/'phase1_cases.jsonl') if q['split']=='dev_mine'}
        peers=read(src/'admitted.json')['neighbors']
        def lookup(i,j):
            if j is None:return dict.fromkeys(FIELDS,0)
            c=training_code(peers[i][j])
            info=read(src/'blind'/(i+'.json'))['candidates'][j]
            assert info['ok'] and info['sha']==sha(c)
            r=read(src/'scores'/(sha(refs[i]+fp+c)+'.json'))
            assert not r['timeout']
            return {k:r[k] for k in FIELDS}
    else:
        assert digest(src/'paired.json')==past['pairs'] and not past['timeouts']
        scores={q['id']:q['metrics'] for q in read(src/'paired.json')}
        def lookup(i,j):return scores[i][j]
    rows={i:{k:lookup(i,v) for k,v in q.items()} for i,q in choices.items()}
    pin(dest/'paired.json',rows)
    result={}
    for k in FIELDS:
        initial,a,b=[np.array([rows[i][v][k] for i in sorted(rows)],float) for v in ['initial','before','after']]
        assert abs(a.mean()-past['methods']['matched']['mean'][k])<1.e-9
        assert abs(initial.mean()-past['methods']['original']['mean'][k])<1.e-9
        result[k]=dict(fit.summary(a,b),initial=float(initial.mean()))
    p=result[NORM]
    passed=p['delta']>=.01 and p['ci95'][0]>0 if src==SRC else p['delta']>=0 and p['new']>=p['initial']+.01
    passed=passed and result['valid_single']['delta']>=0
    pin(dest/'report.json',dict(metrics=result,n=len(rows),passed=passed,scoring=fp,timeouts=0,
        changed=sum(v['before']!=v['after'] for v in choices.values()),source=digest(prior/'report.json'),
        seal=digest(dest/'sealed.json'),protocol=digest(OUT/'protocol.json'),pairs=digest(dest/'paired.json')))
    return passed


if __name__=='__main__':
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),fit=digest(fit.OUT/'report.json'),
            mine=digest(prev.MINE/'report.json'),dev=digest(prev.OUT/'report.json'),
            gate=read(fit.OUT/'protocol.json')['transfer']))
        for src,prior,name in [(SRC,prev.MINE,'mine'),(DEV,prev.OUT,'dev')]:
            dest=OUT/name
            if not (dest/'sealed.json').exists():select(src,prior,dest)
            if not (dest/'report.json').exists():evaluate(src,prior,dest)
            p=read(dest/'report.json')
            assert p['protocol']==digest(OUT/'protocol.json') and p['seal']==digest(dest/'sealed.json')
            print(name,p['n'],p['changed'],p['metrics'][NORM],p['passed'])
            if not p['passed']:break

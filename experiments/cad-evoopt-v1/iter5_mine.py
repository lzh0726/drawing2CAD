"""Compare image-only ranking on the same Dev-Mine200 near-program choices after internal success."""
from pathlib import Path
import fcntl
import os

import numpy as np
from bench_manifest import RUN, SIM, lines, read, digest, publish
from iter2_joint import sha, pin, NORM, FIELDS, BASE
from iter2_library import training_code, ix
import iter5_rank as rank

SRC=RUN/'iteration2/spatial_mine200'
OUT=RUN/'iteration2/interval_rank_mine'


def predict():
    fit=read(rank.OUT/'report.json')
    assert fit['advance'] and fit['weights']==digest(rank.OUT/'weights.npz')
    assert fit['protocol']==digest(rank.OUT/'protocol.json')
    assert digest(Path(rank.__file__))==read(rank.OUT/'protocol.json')['script']
    audit=read(SIM/'split_audit.json')
    assert audit['status']=='passed' and not any(audit['intersections'].values())
    assert digest(ix.PARENT)==audit['pool_candidates_sha256']
    assert digest(SIM/'phase1_cases.jsonl')==audit['phase1_cases_sha256']
    images={r['id']:dict(id=r['id'],images=r['images']) for r in lines(SIM/'phase1_cases.jsonl') if r['split']=='dev_mine'}
    manifest=read(SRC/'sealed.json')
    options=read(SRC/'admitted.json')['neighbors']
    assert len(manifest)==len(images)==len(options)==200 and set(images)==set(options)=={v['id'] for v in manifest}
    wanted={p['id']:p['key'] for peers in options.values() for p in peers}
    assert not set(images).intersection(wanted)
    desc={}
    for part in read(ix.ROOT/'index.json'):
        p=ix.path(part['shard'])
        assert digest(p)==part['sha']
        with np.load(p,allow_pickle=False) as f:
            rows=[(j,k) for j,k in enumerate(f['ids'].tolist()) if k in wanted]
            if not rows:continue
            keys=f['keys']
            features=f['desc']
            for j,k in rows:
                assert wanted[k]==keys[j]
                desc[k]=features[j].copy()
    assert desc.keys()==wanted.keys()
    with np.load(rank.OUT/'weights.npz',allow_pickle=False) as f:
        model=dict(f)
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),training=digest(rank.OUT/'report.json'),
        inputs=digest(SRC/'sealed.json'),n=200,arms='current, image ranker, first, oracle for diagnosis',
        gate='paired Norm improvement >= 0.01, lower95 positive, no timeouts or lower validity',seed=42))
    decisions={}
    for row in manifest:
        sid=row['id']
        path=SRC/'blind'/(sid+'.json')
        assert digest(path)==row['sha']
        original=read(path)
        assert original['lock']==digest(SRC/'admitted.json')
        target=ix.query(images[sid])[0]
        peers=np.stack([desc[p['id']] for p in options[sid]])
        features,_=rank.signals(np.stack([target]*3),peers)
        z=rank.predict(features.astype('float64'),model)
        assert np.isfinite(z).all()
        valid=[j for j,q in enumerate(original['candidates']) if q['ok']]
        selected=max(valid,key=lambda j:z[j],default=None)
        decisions[sid]=dict(current=original['arms']['value'],learned=selected,first=original['arms']['first'])
    pin(OUT/'sealed.json',decisions)


def evaluate():
    original=read(SRC/'report.json')
    assert original['seal']==digest(SRC/'sealed.json') and original['scoring']==read(BASE/'metrics/C.json')['scoring_implementation']
    fp=original['scoring']
    refs={r['id']:r for r in lines(SIM/'phase1_cases.jsonl') if r['split']=='dev_mine'}
    options=read(SRC/'admitted.json')['neighbors']
    decisions=read(OUT/'sealed.json')
    pairs={}
    for sid in sorted(decisions):
        record=read(SRC/'blind'/(sid+'.json'))
        scores={}
        for j,p in enumerate(options[sid]):
            if not record['candidates'][j]['ok']:continue
            code=training_code(p)
            assert sha(code)==record['candidates'][j]['sha']
            name=sha(refs[sid]['step_sha256']+fp+code)
            scores[j]=read(SRC/'scores'/(name+'.json'))
        picks=decisions[sid]
        picks['oracle']=max(scores,key=lambda j:scores[j][NORM],default=None)
        pairs[sid]={k:scores[j] if j is not None else dict.fromkeys(FIELDS,0) for k,j in picks.items()}
    pin(OUT/'paired.json',pairs)
    draws=np.random.default_rng(42).integers(200,size=(10000,200))
    report={}
    for arm in ('current','learned','first','oracle'):
        means={k:float(np.mean([r[arm][k] for r in pairs.values()])) for k in FIELDS}
        if arm!='learned':
            old=original['methods']['value' if arm=='current' else arm]['mean']
            assert all(abs(old[k]-means[k])<1.e-10 for k in FIELDS)
        delta=np.array([r[arm][NORM]-r['current'][NORM] for r in pairs.values()])
        report[arm]=dict(mean=means,gain=int((delta>1.e-6).sum()),hurt=int((delta< -1.e-6).sum()),
            delta=float(delta.mean()),ci95=np.quantile(delta[draws].mean(1),[.025,.975]).tolist(),
            changes=sum(q[arm]!=q['current'] for q in decisions.values()))
    new=report['learned']
    passed=(new['delta']>=.01 and new['ci95'][0]>0 and not original['timeouts']
            and new['mean']['valid_single']>=report['current']['mean']['valid_single'])
    publish(OUT/'report.json',dict(n=200,methods=report,advance=passed,scorer=fp,timeouts=original['timeouts'],
        protocol=digest(OUT/'protocol.json'),seal=digest(OUT/'sealed.json')))


if __name__=='__main__':
    os.umask(0o077)
    if read(rank.OUT/'report.json')['advance']:
        OUT.mkdir(parents=True,exist_ok=True)
        with (OUT/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (OUT/'report.json').exists():
                predict()
                if (SRC/'report.json').is_file():evaluate()

"""Second-stage geometry ablation on already scored Dev-Mine choices."""
import os, fcntl, time
import numpy as np
from pathlib import Path
from bench_manifest import SIM, read, lines, digest, publish
from iter2_joint import NORM, BASE, sha, pin, FIELDS
from iter8_material import SRC, I, ix, training_code, OUT as BANK
import iter8_rank as rank

OUT=I/'rank_geometry_mine_stable'


def state(phase):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def features():
    # Only target views are used for scoring. The geometry of each retrieved program is known.
    path=SIM/'phase1_cases.jsonl'
    audit=read(SIM/'split_audit.json')
    assert audit['status']=='passed' and not any(audit['intersections'].values())
    assert digest(path)==audit['phase1_cases_sha256'] and digest(ix.PARENT)==audit['pool_candidates_sha256']
    photos={r['id']:dict(id=r['id'],images=r['images']) for r in lines(path) if r['split']=='dev_mine'}
    peer=read(SRC/'admitted.json')['neighbors']
    ids=sorted(photos)
    assert len(ids)==200 and set(ids)==set(peer)
    wanted={q['id']:q['key'] for row in peer.values() for q in row}
    assert not set(wanted).intersection(ids)
    assets={}
    for part in read(ix.ROOT/'index.json'):
        p=ix.path(part['shard'])
        assert digest(p)==part['sha']
        with np.load(p,allow_pickle=False) as info:
            keep=[(j,key) for j,key in enumerate(info['ids'].tolist()) if key in wanted]
            if not keep:continue
            data,hashes=info['desc'],info['keys']
            for j,key in keep:
                assert wanted[key]==hashes[j]
                assets[key]=data[j].copy()
    assert wanted.keys()==assets.keys()
    inputs=read(BANK/'retrieved.json')
    assert not set(inputs).intersection(ids)
    image=np.stack([np.stack([ix.query(photos[i])[0],*[assets[t['id']] for t in peer[i]]]) for i in ids])
    x,agreement=rank.extract(image.reshape(-1,3,8192),np.arange(800).reshape(200,4))
    median=read(rank.OUT/'sealed.json')['median']
    g=np.array([[inputs[t['id']] or median for t in peer[i]] for i in ids])
    assert np.isfinite(g).all() and g.shape==(200,3,7)
    return ids,x,agreement,g


def select():
    result=read(rank.OUT/'report.json')
    assert result['advance'] and result['seal']==digest(rank.OUT/'sealed.json')
    model=read(rank.OUT/'sealed.json')
    assert model['protocol']==digest(rank.OUT/'protocol.json')
    protocol=read(rank.OUT/'protocol.json')
    assert all(digest(Path(k))==v for k,v in protocol['scripts'].items())
    assert protocol['bank']==digest(BANK/'report.json')
    assert read(BANK/'report.json')['retrieved']==digest(BANK/'retrieved.json')
    assert read(BANK/'protocol.json')['sources'][1]==digest(SRC/'admitted.json')
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),model=digest(rank.OUT/'report.json'),
        inputs=digest(SRC/'sealed.json'),sample=200,gate='matched minus original >=.010, lower95>0, above controls, no timeout or validity loss'))
    ids,x,agreement,g=features()
    estimates={}
    for mode in rank.MODES:
        f=rank.OUT/(mode+'.npz')
        assert digest(f)==model['weights'][mode]
        with np.load(f,allow_pickle=False) as db:
            estimates[mode]=rank.base.predict(rank.design(x,g,agreement,mode),db)
        assert np.isfinite(estimates[mode]).all()
    manifest={r['id']:r['sha'] for r in read(SRC/'sealed.json')}
    picks={}
    for n,sid in enumerate(ids):
        p=SRC/'blind'/(sid+'.json')
        assert digest(p)==manifest[sid]
        d=read(p)
        assert d['lock']==digest(SRC/'admitted.json')
        ok=[j for j,c in enumerate(d['candidates']) if c['ok']]
        picks[sid]={name:max(ok,key=lambda j:v[n,j],default=None) for name,v in estimates.items()}
        picks[sid]['original']=d['arms']['value']
    pin(OUT/'sealed.json',picks)


def compare():
    prior=read(SRC/'report.json')
    assert prior['seal']==digest(SRC/'sealed.json') and not prior['timeouts']
    fp=read(BASE/'metrics/C.json')['scoring_implementation']
    assert fp==prior['scoring']
    refs={r['id']:r['step_sha256'] for r in lines(SIM/'phase1_cases.jsonl') if r['split']=='dev_mine'}
    choices=read(OUT/'sealed.json')
    peer=read(SRC/'admitted.json')['neighbors']
    rows={}
    for sid,sel in choices.items():
        rec=read(SRC/'blind'/(sid+'.json'))
        scores={}
        for j in set(sel.values()):
            if j is None:scores[j]=dict.fromkeys(FIELDS,0);continue
            program=training_code(peer[sid][j])
            assert rec['candidates'][j]['sha']==sha(program) and rec['candidates'][j]['ok']
            scores[j]=read(SRC/'scores'/(sha(refs[sid]+fp+program)+'.json'))
            assert not scores[j]['timeout']
        rows[sid]={k:scores[j] for k,j in sel.items()}
    assert len(rows)==200
    methods={}
    draws=np.random.default_rng(42).integers(len(rows),size=(10000,len(rows)))
    for mode in ('original',*rank.MODES):
        means={k:float(np.mean([r[mode][k] for r in rows.values()])) for k in FIELDS}
        d=np.array([r[mode][NORM]-r['original'][NORM] for r in rows.values()])
        methods[mode]=dict(mean=means,delta=float(d.mean()),gain=int((d>1.e-6).sum()),hurt=int((d< -1.e-6).sum()),
            ci95=np.quantile(d[draws].mean(1),[.025,.975]).tolist(),severe=int((d<-.3).sum()),severe_sum=float(d[d<-.3].sum()))
    before=methods['original']['mean']
    assert all(abs(before[k]-prior['methods']['value']['mean'][k])<1.e-9 for k in FIELDS)
    z=methods['matched']
    passed=(z['delta']>=.01 and z['ci95'][0]>0 and z['mean']['valid_single']>=before['valid_single']
            and z['delta']>max(methods['vision']['delta'],methods['shuffled']['delta']))
    pin(OUT/'paired.json',rows)
    publish(OUT/'report.json',dict(n=200,methods=methods,passed=passed,scorer=fp,
            protocol=digest(OUT/'protocol.json'),seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json')))


def run():
    state('wait_rank')
    with (rank.OUT/'lock').open('r') as f:
        fcntl.flock(f,fcntl.LOCK_SH)
        if read(rank.OUT/'state.json')['phase']=='geometry_not_confirmed' or not read(rank.OUT/'report.json')['advance']:
            state('gate_not_met')
            return
    state('select')
    select()
    state('assessment')
    compare()
    state('completed')


if __name__=='__main__':
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:run()
            except Exception:
                state('attention_required')
                raise

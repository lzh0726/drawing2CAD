"""Dev-Mine only. Apply the pre-registered training decision in the selected pose."""
import fcntl,os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from bench_manifest import digest,read
from iter73_physical import pin,phys,check
import iter66_mine as m
import iter81_axes as axes

OUT=m.D/'stretch_mine'
TRIAL=m.D/'substantial_physical'
CHECK=m.D/'axis_preflight'
TRIAL_PROTOCOL='6aceaeca5764b2934e1ffbc6cb3dedf3ee87b370d3a758b8d14255b7b0f7a036'
REPLAY='3c11d872607d19edb26248a358d87d88587184af6c39173fd6f51085776aeee7'


def ready():
    assert digest(CHECK/'report.json')==REPLAY
    for src in (CHECK,TRIAL):
        plan=src/'protocol.json'
        if src==TRIAL:assert digest(plan)==TRIAL_PROTOCOL
        assert all(digest(Path(k+'.py'))==h for k,h in read(plan)['scripts'].items())
        if not (src/'report.json').is_file():return False
        v=read(src/'report.json')
        assert v['protocol']==digest(plan) and v['status']=='completed'
        if not v['passed']:return False
    assert v['n']==582 and v['attempted']==231 and v['timeouts']==0 and v['counts']['accepted']>=208
    assert v['seal']==digest(TRIAL/'sealed.json') and v['pairs']==digest(TRIAL/'paired.json')
    assert v['metrics'][m.NORM]['ci95'][0]>0
    assert all(v['metrics'][f]['delta']>=0 for f in (m.RAW,m.SCALE,'valid_single'))
    return True


def correct(bridge,photo,v,asset,widths,forecasts):
    key=v['source']
    out=dict(status='no_grid',code=v['code'],applied=0,attempted=0,visual_ok=False,turn=v['turn'])
    obs=m.vote.registered(v,asset[0],asset[1])
    if obs is None:return out
    grid,geom=obs
    label,x=axes.proposal(asset,v['turn'],grid,geom,widths,forecasts)
    if x is None:return dict(out,status=label)
    out['attempted']=1
    prior=phys.construct(bridge,dict(label='cut',peers=[key],cuts=[]),lambda _:(v['code'],geom),{key:grid})
    if prior['status']!='cut_only':return dict(out,status=prior['status'])
    c,d,vol,_=geom
    text,scale,move=axes.program(v['code'],geom,x)
    result=phys.execute(bridge,text)
    if not result:return dict(out,status='invalid')
    err=abs(result['volume']/(vol*scale.prod())-1.)
    drift=max(abs(result['dimensions']-d*scale).max(),abs(result['center']-c-move).max())/d.max()
    if err>.02 or drift>.002:return dict(out,status='geometry')
    assert m.sha(text)!=v['sha']
    out.update(status='accepted',code=text,applied=1,scale=scale.tolist(),move=move.tolist())
    pre,post=[m.visual(bridge,photo,t) for t in (v['code'],text)]
    if pre['ok'] and post['ok']:
        out['visual_ok']=bool(post['value']-pre['value']>.003 and post['reg']-pre['reg']>=-.015)
    return out


def prepare(photos,records,models):
    m.cp.OUT=OUT
    bridge=m.cp.sandbox()
    for name in ('cad_worker_a6000.py','cad_worker_bridge.py'):
        assert digest(OUT/'sandbox'/name)==digest(TRIAL/'sandbox'/name)
    check(bridge)
    m.state('sources')
    keys={v['source']:v['key'] for _,c in records.values() for v in c.values()}
    assert all(keys[v['source']]==v['key'] for _,c in records.values() for v in c.values())
    assets=axes.sources(keys)
    protocol=digest(OUT/'protocol.json')
    predicted={}
    ids=sorted(records)
    for start in range(0,len(ids),12):
        subset=ids[start:start+12]
        x=np.stack([m.ix.query(photos[i])[0] for i in subset])
        p,q=m.vote.predict(models,x)
        for j,i in enumerate(subset):
            predicted[i]=(axes.stretch.widths(photos[i],x[j,0]),(p[j],q[j]))
    def one(i):
        plans,candidates=records[i]
        path=OUT/'blind'/(i+'.json')
        if not path.exists():
            answers={k:correct(bridge,photos[i],v,assets[v['source']],*predicted[i]) for k,v in candidates.items()}
            pin(path,dict(id=i,keys=plans,answers=answers,protocol=protocol))
        row=read(path)
        assert row['id']==i and row['protocol']==protocol and row['keys']==plans
        assert row['answers'].keys()==candidates.keys()
        for k,a in row['answers'].items():
            assert (a['status']=='accepted')==bool(a['applied'])==(m.sha(a['code'])!=candidates[k]['sha'])
        return i,digest(path)
    files={}
    with ThreadPoolExecutor(4) as pool:
        for i,h in pool.map(one,ids):
            files[i]=h
            m.state('construct',len(files))
    pin(OUT/'sealed.json',dict(protocol=protocol,files=files))


def run():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    m.state('verify')
    photos,records=m.inputs()
    models=m.vote.predictors()
    m.vote.check(models)
    pin(OUT/'protocol.json',dict(n=200,source=m.SOURCE,split=digest(m.SIM/'split_audit.json'),
        trial=digest(TRIAL/'report.json'),replay=REPLAY,images=digest(m.SIM/'phase1_cases.jsonl'),
        scripts={k:digest(Path(k+'.py')) for k in ('iter82_mine','iter81_axes','iter66_mine','iter66_voted',
                'iter60_trial','iter68_stretch','iter71_stretch','iter73_physical','iter77_datum','iter79_large','iter2_bank')},
        scope='Frozen Dev-Mine 200 retrievals. No validation or test query. Seal both policies before scoring.',
        main='current/cut in shared round 66 scorer means the axis correction, no material removed. Keep prior on any guard failure.',
        secondary='guarded adds 8-view value delta > .003 and reg drop <= .015. base is the historical visual retrieval.',
        gate='Current Norm +.010 or better with lower95 >0. No loss of Raw, Scale or single, no timeout in either arm.'))
    if not (OUT/'sealed.json').exists():prepare(photos,records,models)
    m.state('compare')
    m.assess(records)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    if not ready():raise SystemExit('Training confirmation required')
    os.umask(0o077)
    os.nice(13)
    m.OUT=OUT
    for folder in ('blind','scores'):(OUT/folder).mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                m.state('completed',200)
            except Exception:
                m.state('attention_required')
                raise

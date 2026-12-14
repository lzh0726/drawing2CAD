"""Complete the 2x2 within-question comparison on Dev60 using only the ten missing inputs."""
import os,fcntl,base64
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import iter69_dev as dev
from iter69_dev import m,lines,MAN,read,digest,pin,sha,NORM,SCALE,RAW,FIELDS,summary
from iter11_pose import rotation

OUT=m.D/'factorial_dev'
SRC=dev.OUT
JOIN='c50387102fc71b3b09f5e8745f57d52d2f14d78baf358e86f012e54421f29453'


def check(views,items):
    assert digest(SRC/'joined.json')==JOIN
    for k,h in read(SRC/'joined.json').items():
        assert digest(SRC/(('sealed' if k=='cut' else k)+'.json'))==h
    cfg=read(SRC/'protocol.json')
    assert all(digest(Path(k+'.py'))==h for k,h in cfg['scripts'].items())
    scores=dev.rank(views,items)
    plans=read(SRC/'choices.json')
    chosen=read(SRC/'picked.json')
    assert plans.keys()==chosen.keys()==items.keys()
    switched,flips,ties,turned={},0,0,0
    m.cp.OUT=OUT
    bridge=m.cp.sandbox()
    for i,row in items.items():
        old=row['current']
        c=row['candidates']
        plan=plans[i]
        def choose(seq):
            a,b=[max(seq,key=lambda k:scores[i,k][s]) for s in ('geometry','kernel')]
            return dict(current=old,geometry=a,kernel=b,winner=a if a==b else old)
        a=choose(list(c))
        b=choose(sorted(c))
        ties+=any(sum(scores[i,k][s]==scores[i,a[s]][s] for k in c)>1 for s in ('geometry','kernel'))
        flips+=a['winner']!=b['winner']
        assert a==plan
        key=a['winner']
        v=chosen[i][1][key]
        assert chosen[i][0]==dict(winner=key)
        assert v['sha']==sha(v['code'])
        assert all(c[key][s]==v[s] for s in ('source','key','turn'))
        if old!=key:
            switched[i]=({'winner':old},{old:c[old]})
        if v['turn'] and old!=key:
            dims,center,vol=dev.frame(bridge,dev.training_code(dict(id=v['source'])))
            delta,_=dev.offset(v['turn'],dims,center)
            q=rotation(v['turn'])
            size,origin,vnew=dev.frame(bridge,v['code'])
            assert np.allclose(size,abs(q)@dims,rtol=1.e-5,atol=1.e-5)
            assert np.allclose(origin,q@center+delta,atol=1.e-5*dims.max()) and np.isclose(vnew,vol,rtol=1.e-6)
            turned+=1
        else:assert v==c[key]
    assert len(switched)==10
    return switched,dict(ties=ties,flips=flips,rotations=turned)


def compare(rows):
    assert len(rows) in (60,200)
    def value(k,f):
        v=np.array([rows[i][k][f] for i in sorted(rows)],float)
        assert np.isfinite(v).all() and v.min()>=0 and v.max()<=1.000001
        return v
    stats={}
    for name,k,j in [('cut','original','cut'),('swap','original','consensus'),('joint','original','guarded'),
                     ('cut_after_swap','consensus','guarded'),('swap_given_cut','cut','guarded')]:
        stats[name]={f:summary(value(k,f),value(j,f)) for f in FIELDS}
    interaction={}
    for f in FIELDS:
        x=value('cut',f)-value('original',f)
        y=value('guarded',f)-value('consensus',f)
        interaction[f]=summary(x,y)
        assert abs(interaction[f]['delta']-stats['joint'][f]['delta']+stats['cut'][f]['delta']+stats['swap'][f]['delta'])<1.e-10
    return dict(metrics=stats,interaction=interaction)


def mine():
    pool=m.D/'consensus_cut'
    base=m.D/'cut_mine'
    assert digest(pool/'report.json')=='d52261c8894afe5618a64649f677e5f22744d3dbd4dced9786aeaef439f8305d'
    assert digest(base/'report.json')=='6e30fd36a3e75a4054f6945a847ff7569f48ca989cc4a5fa520d56cc79ecfb1f'
    for d in (pool,base):
        assert digest(d/'paired.json')==read(d/'report.json')['pairs']
    assert digest(pool/'joined.json')==read(pool/'report.json')['seal']
    j=read(pool/'joined.json')
    assert j['prior']==digest(base/'sealed.json') and j['extra']==digest(pool/'sealed.json')
    prim=read(base/'paired.json')
    old=read(pool/'paired.json')
    fixed,extra=[read(d/'sealed.json')['files'] for d in (base,pool)]
    rows={}
    for i,k in j['keys'].items():
        p=(pool if i in extra else base)/'blind'/(i+'.json')
        assert digest(p)==(extra if i in extra else fixed)[i]
        allow=read(p)['answers'][k]['visual_ok']
        r=old[i]
        assert r['original']==prim[i]['current']['original']
        rows[i]=dict(original=r['original'],cut=prim[i]['current']['guarded'],consensus=r['consensus'],
                     guarded=r['both'] if allow else r['consensus'])
    assert len(rows)==200
    return compare(rows)


def score(switched,checks):
    from score_stage import p1
    with (SRC/'lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH)
        r=read(SRC/'report.json')
        assert r['status']=='completed' and r['seal']==JOIN and r['pairs']==digest(SRC/'paired.json') and not r['timeouts']
    before=read(SRC/'paired.json')
    fp=''.join(digest(p1.LEGACY/k) for k in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==r['scoring']==read(m.BASE/'metrics/C.json')['scoring_implementation']
    files=read(OUT/'sealed.json')
    assert files['protocol']==digest(OUT/'protocol.json') and files['files'].keys()==switched.keys()
    assert digest(MAN/'bench_refs.jsonl')==read(m.RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    assert refs.keys()==before.keys() and len(before)==60
    def one(i):
        old=before[i]
        cut=old['guarded']
        if i in switched:
            path=OUT/'blind'/(i+'.json')
            assert digest(path)==files['files'][i]
            a=read(path)
            assert a['id']==i and a['keys']==switched[i][0] and a['protocol']==files['protocol']
            v=a['answers'][a['keys']['winner']]
            cut=old['original']
            if v['visual_ok']:
                assert v['applied']
                ref=refs[i]
                step=Path(ref['step_path']).resolve()
                assert step.is_relative_to(Path('/data/lzh')) and 'holdout' not in step.parts and digest(step)==ref['step_sha256']
                dst=OUT/'scores'/(sha(ref['step_sha256']+fp+v['code'])+'.json')
                if not dst.exists():
                    enc=base64.b64encode(step.read_bytes()).decode()
                    a=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+v['code']+'\n```',enc)
                    bad=a.get('status')=='scoring_timeout'
                    pin(dst,dict(**{f:0 if bad else a[f] for f in FIELDS},timeout=bad))
                cut=read(dst)
        else:assert old['original']==old['consensus']
        return i,dict(**old,cut=cut)
    m.state('score')
    with ThreadPoolExecutor(3) as threads:rows=dict(threads.map(one,sorted(refs)))
    pin(OUT/'paired.json',rows)
    dev60=compare(rows)
    assert dev60['metrics']['joint']==r['metrics']['guarded']
    hyp=dev60['metrics']['cut']
    timeouts=sum(v['cut'].get('timeout',False) for v in rows.values())
    passed=not timeouts and not checks['flips'] and hyp[NORM]['delta']>=.010 and hyp[NORM]['ci95'][0]>0 and all(
        hyp[f]['delta']>=0 for f in (SCALE,RAW,'valid_single'))
    pin(OUT/'report.json',dict(n=60,status='completed',passed=bool(passed),protocol=files['protocol'],scoring=fp,
        seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json'),prior=digest(SRC/'report.json'),checks=checks,
        timeouts=timeouts,extra=len(list((OUT/'scores').glob('*.json'))),dev=dev60,mine=mine()))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    os.umask(0o077)
    os.nice(13)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    m.OUT=OUT
    for name in ('blind','scores'):(OUT/name).mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                m.state('audit')
                views,items=dev.inputs()
                switched,checks=check(views,items)
                pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),parent=JOIN,checks=checks,
                    purpose='Dev60 factorial, add the missing original plus guarded cut on ten switched items. No change on generated answers. Recheck tie order, pose invariance and 200-case interaction.',
                    gate='Original plus guarded cuts: Norm delta >=.010, lower95 positive, Raw Scale single non-decreasing, no timeouts or ordering flips. Exploratory only.'))
                if not (OUT/'sealed.json').exists():
                    nets=m.vote.predictors()
                    m.vote.check(nets)
                    m.prepare(views,switched,nets)
                score(switched,checks)
                m.state('completed',60)
            except Exception:
                m.state('attention_required')
                raise

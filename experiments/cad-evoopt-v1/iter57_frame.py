"""Paired centre and longest-side controls on the sealed 64 training cut trials."""
import base64,fcntl,os,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import iter55_trial as trials
from iter55_trial import FIELDS,NORM,BASE,sha,pin,read,digest,publish,cp,execute
from iter55_stats import SIZES,TOTAL
from iter9_selective import summary

OUT=trials.OUT.parent/'cut_frame'
OLD='28b098f844ebf9089ce6158eda9a930277f50d0b572c036e3f974139c3ed0bb3'
ARMS=('same','center','length','both')


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def reframe(code,src,dst,scale):
    if scale==1:
        if np.array_equal(src,dst):return code
        return code+'\nresult = result.translate('+repr(tuple((dst-src).tolist()))+')'
    return (code+'\npart = result.val() if isinstance(result,cq.Workplane) else result'
            +f'\nresult = part.translate({tuple((-src).tolist())!r}).scale({scale!r}).translate({tuple(dst.tolist())!r})')


def measured(bridge,code):
    r=execute(bridge,code)
    assert r and min(r['dimensions'])>0 and r['volume']>0
    return np.array(r['center']),np.array(r['dimensions']),float(r['volume'])


def check(bridge):
    code="import cadquery as cq\nresult=cq.Workplane('XY').box(12,4,2).translate((5,7,9))"
    c,d,v=measured(bridge,code)
    for end,scale in [(c,1.),(np.zeros(3),1.),(c,1.25),(np.array([-3.,-2.,9.]),1.25)]:
        x,y,z=measured(bridge,reframe(code,c,end,scale))
        assert np.allclose(x,end) and np.allclose(y,d*scale) and np.isclose(z,v*scale**3)


def prepare(bridge,seal):
    protocol=digest(OUT/'protocol.json')
    def task(k):
        src=trials.OUT/'blind'/f'{k:02d}.json'
        dst=OUT/'blind'/src.name
        assert digest(src)==seal['rows'][k]
        row=read(src)
        if not dst.exists():
            code=row['rounds'][-1]['code'] if row['rounds'] else row['original']
            programs={label:code for label in ARMS}
            shift=ratio=0.
            if row['rounds']:
                c,d,_=measured(bridge,row['original'])
                u,e,v=measured(bridge,code)
                shift=float(max(abs(c-u))/max(d))
                ratio=float(max(d)/max(e))
                end=c if shift>1.e-5 else u
                factor=ratio if abs(ratio-1)>1.e-5 else 1.
                for arm in ARMS[1:]:
                    dst_center=end if arm in ('center','both') else u
                    scale=factor if arm in ('length','both') else 1.
                    programs[arm]=reframe(code,u,dst_center,scale)
                for changed in set(programs.values())-{code}:
                    t=next(a for a,b in programs.items() if b==changed)
                    x,y,z=measured(bridge,changed)
                    scale=factor if t in ('length','both') else 1.
                    goal=end if t in ('center','both') else u
                    assert max(abs(x-goal))<=1.e-5*max(d) and max(abs(y-e*scale))<=1.e-5*max(d)
                    assert np.isclose(z,v*scale**3,rtol=1.e-5)
            pin(dst,dict(protocol=protocol,programs=programs,shift=shift,ratio=ratio,source=digest(src)))
        assert read(dst)['protocol']==protocol
        return digest(dst)
    rows=[]
    with ThreadPoolExecutor(6) as pool:
        for h in pool.map(task,range(64)):
            rows.append(h)
            state('frame',len(rows))
    pin(OUT/'sealed.json',dict(protocol=protocol,rows=rows))


def measure(items,trial,prev):
    from score_stage import p1
    seal=read(OUT/'sealed.json')
    fp=''.join(digest(p1.LEGACY/f) for f in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==prev['scoring']==read(BASE/'metrics/C.json')['scoring_implementation']
    assert digest(trials.OUT/'paired.json')==prev['pairs']
    control=read(trials.OUT/'paired.json')
    def score(k):
        src=OUT/'blind'/f'{k:02d}.json'
        assert digest(src)==seal['rows'][k]
        r=read(src)
        ref=items[trial[k]['q']]
        path=Path(ref['step_path']).resolve()
        assert path.is_relative_to(Path('/data/lzh')) and 'holdout' not in path.parts and digest(path)==ref['step_sha256']
        entry=control[k]
        scores={}
        for arm,code in r['programs'].items():
            name=sha(ref['step_sha256']+fp+code)+'.json'
            frozen=trials.OUT/'scores'/name
            dst=OUT/'scores'/name
            if frozen.exists():m=read(frozen)
            else:
                if not dst.exists():
                    step=base64.b64encode(path.read_bytes()).decode()
                    v=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',step)
                    timeout=v.get('status')=='scoring_timeout'
                    pin(dst,dict(**{f:0 if timeout else v[f] for f in FIELDS},timeout=timeout))
                m=read(dst)
            scores[arm]=m
        assert scores['same']==entry['after'] and trial[k]['stratum']==entry['stratum']
        return dict(scores=scores,before=entry['before'],stratum=entry['stratum'],high=(entry['drift'] or 0)>.01,
                    changed=entry['changed'],shift=r['shift'],ratio=r['ratio'])
    cases=[]
    with ThreadPoolExecutor(5) as pool:
        for data in pool.map(score,range(64)):
            cases.append(data)
            state('occt',len(cases))
    pin(OUT/'paired.json',cases)
    return cases


def summarize(cases):
    assert len(cases)==64
    groups={}
    for label,group in [('all',cases),('high',[r for r in cases if r['high']]),
                        ('small',[r for r in cases if r['changed'] and not r['high']])]:
        metrics={}
        for field in FIELDS:
            y=np.array([[r['before'][field],*[r['scores'][a][field] for a in ARMS]] for r in group],float)
            assert np.isfinite(y).all() and np.min(y)>=0 and np.max(y)<=1.000001
            v,b,c,d,e=y.T
            metrics[field]=dict(cut=float((b-v).mean()),center=summary(b,c),length=summary(b,d),
                both=summary(b,e),interaction=float((e-c-d+b).mean()),
                max_abs_change=float(np.max(abs(y[:,2:]-b[:,None]))))
        groups[label]=metrics
    rng=np.random.default_rng(42)
    diff=np.zeros((10000,3))
    mean=np.zeros(3)
    for key,size in SIZES.items():
        y=np.array([[r['scores'][a]['iou_raw'] for a in ARMS] for r in cases if r['stratum']==key])
        assert y.shape==(32,4)
        d=y[:,1:]-y[:,:1]
        diff+=size/TOTAL*d[rng.integers(32,size=(10000,32))].mean(1)
        mean+=size/TOTAL*d.mean(0)
    weighted={k:dict(delta=float(mean[j]),ci95=np.quantile(diff[:,j],[.025,.975]).tolist()) for j,k in enumerate(ARMS[1:])}
    timeouts=sum(any(x['timeout'] for x in r['scores'].values()) for r in cases)
    ok=not timeouts and weighted['both']['ci95'][0]>0 and groups['all'][NORM]['max_abs_change']<1.e-4 and groups['all']['valid_single']['max_abs_change']==0
    pin(OUT/'report.json',dict(status='completed',n=len(cases),groups=groups,weighted_raw=weighted,timeouts=timeouts,
        shifted=sum(r['shift']>.00001 for r in cases),shortened=sum(r['ratio']>1.00001 for r in cases),
        passed=bool(ok),protocol=digest(OUT/'protocol.json'),seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json')))


def run():
    state('verify')
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and digest(trials.OUT/'report.json')==OLD
    old=read(trials.OUT/'report.json')
    assert old['seal']==digest(trials.OUT/'sealed.json') and old['protocol']==digest(trials.OUT/'protocol.json')
    cfg=read(trials.OUT/'protocol.json')
    assert all(digest(Path(k+'.py'))==v for k,v in cfg['scripts'].items())
    items,_,trial=trials.sample()
    assert trial==cfg['sample']
    cp.OUT=OUT
    bridge=cp.sandbox()
    assert digest(OUT/'sandbox/cad_worker_a6000.py')==digest(trials.OUT/'sandbox/cad_worker_a6000.py')
    check(bridge)
    pin(OUT/'protocol.json',dict(parent=OLD,script=digest(Path(__file__)),design='64 training cases, same final cut, restore center and/or longest side of pre-cut OCCT box. Ignore shifts or scales <=1e-5 relative.',
        primary='All original strata weighted Raw: both minus same. No timeout, lower95>0 and max Norm deviation <1e-4, all singles retained. Diagnostic only.'))
    prepare(bridge,read(trials.OUT/'sealed.json'))
    summarize(measure(items,trial,old))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(13)
    for file in ('blind','scores'):(OUT/file).mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                state('completed',64)
            except Exception:
                state('attention_required')
                raise

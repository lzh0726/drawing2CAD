"""Replay three sealed training policies in CAD. Identical answers add exactly zero."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import os,fcntl
import numpy as np
from bench_manifest import digest,read,lines
from iter73_physical import s,phys,pin,affine,check,FIELDS,NORM,RAW,SCALE
from iter77_datum import delta
from iter80_transfer import bootstrap
import iter87_candidates as prev

SOURCE='a3c85c880530d714573d57089c9da640a35adcd2519ee2eab2933d79f186370e'
OUT=prev.OUT.parent/'resize_physical'
ARMS=('first_fit','rank_only','fit_rank')


def inputs():
    root=prev.OUT
    assert digest(root/'report.json')==SOURCE
    report=read(root/'report.json')
    assert report['passed'] and report['odd']==0 and report['n']==2048
    for k,file in [('protocol','protocol'),('seal','sealed'),('pairs','paired')]:
        assert digest(root/(file+'.json'))==report[k]
    plan=read(root/'protocol.json')
    frozen=read(root/'sealed.json')
    assert all(digest(Path(f+'.py'))==h for f,h in plan['scripts'].items())
    items,groups,prior=prev.inputs()
    assert groups==plan['groups'] and frozen['protocol']==report['protocol']
    tasks=[]
    for i,(g,r) in enumerate(zip(groups,frozen['rows'],strict=True)):
        assert len(set(g))==4 and r['i']==i and prior[i]==r['edits'][0]
        a,b=prev.pick(r['original']),prev.pick(r['final'])
        assert (a,b)==(r['old_rank'],r['new_rank'])
        keys=[(0,r['edits'][0] is not None),(a,False),(b,r['edits'][b] is not None)]
        if len(set(keys))>1:
            tasks.append(dict(index=i,q=g[0],peers=g[1:],actions=keys,edits=r['edits'],label='resize',approved=True))
    assert len(tasks)==658 and len({g[0] for g in groups})==2048
    return items,tasks,[g[1] for g in groups]


def construct(bridge,t,fetch,grid):
    originals={}
    initial=fetch(t['peers'][0])
    def apply(slot,edit):
        j=t['peers'][slot]
        if j not in originals:
            code,geom=fetch(j) if slot else initial
            v=phys.construct(bridge,dict(label='cut',peers=[j],cuts=[]),lambda _:(code,geom),grid)
            originals[j]=(v['status'],code,geom)
        ok,code,geom=originals[j]
        if ok!='cut_only':return ok,initial[0]
        if not edit:return 'kept',code
        c,d,vol,_=geom
        x,m=np.array(t['edits'][slot])
        text,scale=affine(code,c,d,x)
        assert np.allclose(scale,x,rtol=1.e-9,atol=1.e-9) and np.allclose(delta(c,d,x),m,rtol=1.e-9,atol=1.e-9)
        if max(abs(m))>1.e-7*d.max():text+='\nresult = result.translate('+repr(tuple(m.tolist()))+')'
        obj=phys.execute(bridge,text)
        if not obj:return 'invalid',code
        err=abs(obj['volume']/(vol*scale.prod())-1.)
        drift=max(abs(obj['dimensions']-d*scale).max(),abs(obj['center']-c-m).max())/d.max()
        if err>.02 or drift>.002:return 'geometry',code
        return 'adjusted',text
    actions=list(map(tuple,t['actions']))
    cache={a:apply(*a) for a in dict.fromkeys(actions)}
    status,codes=zip(*(cache[a] for a in actions))
    return dict(status=status,original=codes[0],cut=codes[1],final=codes[2])


def prepare(items,tasks):
    phys.cp.OUT=OUT
    bridge=phys.cp.sandbox()
    for name in ('cad_worker_a6000.py','cad_worker_bridge.py'):
        assert digest(OUT/'sandbox'/name)==digest(OUT.parent/'substantial_physical/sandbox'/name)
    check(bridge)
    grid=np.load(s.NEW,mmap_mode='r',allow_pickle=False)
    photos=s.features()
    lookup={r['id']:r for r in lines(phys.PARENT)}
    def fetch(j):return phys.piece(j,items,lookup,photos,grid)
    lock=digest(OUT/'protocol.json')
    def one(n):
        f=OUT/'blind'/f'{n:03d}.json'
        if not f.exists():pin(f,dict(**construct(bridge,tasks[n],fetch,grid),index=n,protocol=lock))
        z=read(f)
        assert z['index']==n and z['protocol']==lock and len(z['status'])==3
        return digest(f)
    ids=[]
    with ThreadPoolExecutor(4) as pool:
        for h in pool.map(one,range(len(tasks))):
            ids.append(h)
            phys.state('construct',len(ids))
    pin(OUT/'sealed.json',dict(protocol=lock,rows=ids))


def summarize(groups,tasks,pairs):
    ix=[t['index'] for t in tasks]
    assert len(pairs)==len(set(ix))==len(tasks)==658 and len(groups)==2048
    assert all(groups[t['index']]==t['peers'][0] for t in tasks)
    data=np.array([[[p[a][f] for f in FIELDS] for a in ('original','cut','final')] for p in pairs],float)
    assert data.shape==(658,3,5) and np.isfinite(data).all() and data.min()>=0 and data.max()<=1.000001
    comparisons={}
    for k in (0,1):
        dif=np.zeros((len(groups),len(FIELDS)))
        dif[ix]=data[:,2]-data[:,k]
        ci=bootstrap(dif,groups)
        comparisons[ARMS[k]]={f:dict(delta=float(x.mean()),ci95=ci[j].tolist(),up=int((x>1.e-6).sum()),
            down=int((x< -1.e-6).sum()),severe=int((x<-.10).sum())) for j,(f,x) in enumerate(zip(FIELDS,dif.T))}
    timeouts=sum(any(p[a]['timeout'] for a in ('original','cut','final')) for p in pairs)
    counts={a:dict(Counter(p['status'][k] for p in pairs)) for k,a in enumerate(ARMS)}
    passed=not timeouts and comparisons['first_fit'][NORM]['delta']>=.003 and all(
        m[NORM]['ci95'][0]>0 and all(m[f]['delta']>=0 for f in [RAW,SCALE,'valid_single']) for m in comparisons.values())
    return dict(passed=bool(passed),timeouts=timeouts,counts=counts,comparisons=comparisons,
        trial_means={k:dict(zip(FIELDS,v.tolist())) for k,v in zip(ARMS,data.mean(0))})


def run():
    items,tasks,groups=inputs()
    pin(OUT/'protocol.json',dict(tasks=tasks,groups=groups,source=SOURCE,n=2048,untouched=1390,arms=ARMS,
        scripts={n:digest(Path(n+'.py')) for n in ('iter88_physical','iter87_candidates','iter80_transfer','iter73_physical','iter60_trial','iter55_cut','iter77_datum')},
        scope='Training OCCT, original=first_fit, cut=rank_only (no cutting), final=fit_rank. Bad source -> original first. Bad edit -> unedited source.',
        gate='At least .003 Norm over first_fit. Both paired lower95 >0, no declines in Raw, Scale, single; no timeout. Development only.'))
    if not (OUT/'sealed.json').exists():prepare(items,tasks)
    phys.state('occt')
    pairs,fp=phys.assess(items,tasks)
    pin(OUT/'report.json',dict(n=len(groups),sources=len(set(groups)),attempted=len(tasks),unchanged=len(groups)-len(tasks),
        status='completed',scoring=fp,protocol=digest(OUT/'protocol.json'),seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json'),
        **summarize(groups,tasks,pairs)))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(14)
    phys.OUT=OUT
    for folder in ('blind','scores'):(OUT/folder).mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                phys.state('verify')
                run()
                phys.state('completed',2048)
            except Exception:
                phys.state('attention_required')
                raise

"""Frozen OCCT validation of the selected 231 edits. Other 351 contribute exact zero changes."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os,fcntl
import numpy as np
from bench_manifest import digest,lines,read
from iter73_physical import affine,check,phys,pin,s,FIELDS,NORM,SCALE,RAW
from iter77_datum import delta
from iter78_step import inputs
from iter79_large import group,active,SRC,OUT as SCREEN,SOURCE

OUT=SRC.parent/'substantial_physical'
PARENT='5c562ae7440e2f7437f47bce541c7b53b7d757b55ac96bb742595f4cb4b366d4'


def select():
    assert digest(SCREEN/'report.json')==PARENT and digest(SRC/'report.json')==SOURCE
    r=read(SCREEN/'report.json')
    assert r['passed'] and r['protocol']==digest(SCREEN/'plan.json')
    assert read(SCREEN/'plan.json')['script']==digest(Path('iter79_large.py'))
    assert digest(SRC/'sealed.json')==read(SRC/'report.json')['seal']
    assert digest(SRC/'protocol.json')==read(SRC/'sealed.json')['protocol']
    assert all(digest(Path(n+'.py'))==h for n,h in read(SRC/'protocol.json')['scripts'].items())
    items,raw=inputs()
    plans=read(SRC/'sealed.json')['rows']
    assert len(plans)==len(raw)==1375
    assert all({k:v[k] for k in r}==r for v,r in zip(plans,raw))
    sample=[]
    groups=[]
    for a in read(SCREEN/'plan.json')['rows']:
        v=plans[a['i']]
        assert not v['cut'] and (v['q'],v['j'])==(a['q'],a['j'])
        assert a['fold']==group(v['j']) and a['use']==active(v)
        if not a['fold']:continue
        groups.append(v['j'])
        if a['use']:sample.append(dict(v,label='unchanged',peers=[v['j']],cuts=[],approved=True,index=len(groups)-1))
    assert len(sample)==len(set(t['q'] for t in sample))==231 and len(groups)==582 and len(set(groups))==533
    return items,sample,groups


def build(items,sample):
    phys.cp.OUT=OUT
    bridge=phys.cp.sandbox()
    assert digest(OUT/'sandbox/cad_worker_a6000.py')==digest(phys.OUT.parent/'stretch_physical/sandbox/cad_worker_a6000.py')
    check(bridge)
    features=s.features()
    grid=np.load(s.NEW,mmap_mode='r',allow_pickle=False)
    lookup={r['id']:r for r in lines(phys.PARENT)}
    binding=digest(OUT/'protocol.json')
    def attempt(t):
        j=t['j']
        src,geom=phys.piece(j,items,lookup,features,grid)
        prior=phys.construct(bridge,{**t,'label':'cut'},lambda _:(src,geom),{j:grid[j]})
        row=dict(original=src,cut=src,final=src)
        if prior['status']!='cut_only':return dict(row,status=prior['status'])
        c,d,v,_=geom
        text,x=affine(src,c,d,np.array(t['stretch']))
        move=delta(c,d,x)
        assert np.allclose([x,move],t['variants'][0],atol=1.e-9,rtol=1.e-9)
        if max(abs(move))>1.e-7*d.max():
            text+='\nresult = result.translate('+repr(tuple(move.tolist()))+')'
        out=phys.execute(bridge,text)
        if not out:return dict(row,status='invalid')
        err=abs(out['volume']/(v*x.prod())-1)
        drift=max(abs(out['dimensions']-d*x).max(),abs(out['center']-c-move).max())/d.max()
        if err>.02 or drift>.002:return dict(row,status='geometry')
        return dict(row,status='accepted',final=text)
    def one(k):
        dst=OUT/'blind'/f'{k:03d}.json'
        if not dst.exists():pin(dst,dict(attempt(sample[k]),k=k,protocol=binding))
        v=read(dst)
        assert v['protocol']==binding and v['k']==k and v['original']==v['cut']
        assert (v['status']=='accepted')==(v['original']!=v['final'])
        return digest(dst)
    hashes=[]
    with ThreadPoolExecutor(5) as pool:
        for h in pool.map(one,range(len(sample))):
            hashes.append(h)
            phys.state('construct',len(hashes))
    pin(OUT/'sealed.json',dict(protocol=binding,rows=hashes))


def bootstrap(d,groups):
    _,index,counts=np.unique(groups,return_inverse=True,return_counts=True)
    sums=np.zeros((len(counts),len(FIELDS)))
    np.add.at(sums,index,d)
    rng=np.random.default_rng(42)
    boot=[]
    for _ in range(40):
        take=rng.integers(len(sums),size=(250,len(sums)))
        boot.append(sums[take].sum(1)/counts[take].sum(1)[:,None])
    return np.quantile(np.concatenate(boot),[.025,.975],axis=0).T


def summarize(sample,groups,pairs):
    a=np.array([[[v[k][f] for f in FIELDS] for k in ('original','final')] for v in pairs],float)
    assert a.shape==(231,2,5) and np.isfinite(a).all() and a.min()>=0 and a.max()<=1.000001
    diff=np.zeros((len(groups),len(FIELDS)))
    ix=[v['index'] for v in sample]
    assert len(set(ix))==231 and all(groups[v['index']]==v['j'] for v in sample)
    diff[ix]=a[:,1]-a[:,0]
    ci=bootstrap(diff,groups)
    metrics={k:dict(trial_means=a[:,:,j].mean(0).tolist(),delta=float(diff[:,j].mean()),ci95=ci[j].tolist(),
        up=int((diff[:,j]>1.e-6).sum()),down=int((diff[:,j]<-1.e-6).sum()),severe=int((diff[:,j]<-.1).sum()))
        for j,k in enumerate(FIELDS)}
    timeouts=sum(v['original']['timeout'] or v['final']['timeout'] for v in pairs)
    counts=dict(Counter(v['status'] for v in pairs))
    ok=(not timeouts and counts.get('accepted',0)>=208 and metrics[NORM]['ci95'][0]>0
        and all(metrics[f]['delta']>=0 for f in [RAW,SCALE,'valid_single']))
    return dict(passed=bool(ok),metrics=metrics,counts=counts,timeouts=int(timeouts))


def run():
    items,sample,groups=select()
    pin(OUT/'protocol.json',dict(n=582,changed=231,unchanged=351,source=PARENT,sample=sample,groups=groups,
        scripts={k:digest(Path(k+'.py')) for k in ('iter80_transfer','iter77_datum','iter73_physical','iter60_trial','iter79_large','iter78_step')},
        scope='Training mesh confirmation fold. No tuning after score. Compute absolute means only on 231 attempts, paired deltas on all 582. Group bootstrap by neighbor.',
        gate='At least 208 accepted, positive lower95 Norm gain, Raw/Scale/single not down, no timeouts. Next step if passed is development only.'))
    if not (OUT/'sealed.json').exists():build(items,sample)
    phys.state('occt')
    rows,fp=phys.assess(items,sample)
    pin(OUT/'report.json',dict(n=582,attempted=231,unchanged=351,sources=533,status='completed',scoring=fp,
        protocol=digest(OUT/'protocol.json'),seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json'),**summarize(sample,groups,rows)))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(13)
    phys.OUT=OUT
    for folder in ('blind','scores'):(OUT/folder).mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                phys.state('verify')
                run()
                phys.state('completed',582)
            except Exception:
                phys.state('attention_required')
                raise

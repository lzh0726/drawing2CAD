"""Does the extra predicted gain from guarded axis adjustment survive actual CAD execution?"""
import os,time,fcntl
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from bench_manifest import read,digest,publish,lines
import iter60_trial as phys
from iter71_stretch import OLD,s,OUT as VOTE,FIT,setup
from iter2_joint import pin,NORM,RAW,SCALE,FIELDS

OUT=VOTE.parent/'stretch_physical'
PRIOR=phys.OUT
SIZES={'unchanged':64,'cut':32}
SOURCE='b0212a24f68c884cc8f43c52b36c82e8c8ba70187824c952889dce9a8708ff27'


def sample():
    assert digest(VOTE/'report.json')==SOURCE
    r=read(VOTE/'report.json')
    assert r['passed'] and r['blind']==digest(VOTE/'blind.json') and r['protocol']==digest(VOTE/'protocol.json')
    assert digest(FIT/'report.json')==read(VOTE/'protocol.json')['source']
    assert digest(FIT/'blind.json')==read(FIT/'report.json')['blind']
    assert digest(OLD/'report.json')==read(VOTE/'protocol.json')['cut']
    items,pairs,_=setup()
    omit=set()
    for folder,report in [(PRIOR,'7462675613074ccefa7f02aa183e9a06de9f026c1faafc8b56e6a9644a4d4392'),
                          (phys.prior_trial.OUT,'28b098f844ebf9089ce6158eda9a930277f50d0b572c036e3f974139c3ed0bb3')]:
        assert digest(folder/'report.json')==report and digest(folder/'protocol.json')==read(folder/'report.json')['protocol']
        omit.update(v['q'] for v in read(folder/'protocol.json')['sample'])
    assert len(omit)==192
    plans=read(VOTE/'blind.json')['plans']
    groups={k:[] for k in SIZES}
    for row,t in zip(read(OLD/'blind.json')['rows'],read(FIT/'blind.json')['rows'],strict=True):
        i=row['q']
        assert i==t['q'] and row['candidate']==t['candidate']
        if i in omit or plans.get(str(i),[0,1])[1]!=2:continue
        assert t['status']=='used'
        key='cut' if row.get('extra') else 'unchanged'
        op=[row['first'],*row['same']] if key=='cut' else []
        groups[key].append(dict(q=i,label=key,peers=[row['candidate']],cuts=op,stretch=t['stretch'],approved=True))
    pops={k:len(v) for k,v in groups.items()}
    assert pops=={'cut':283,'unchanged':1188} and len(pairs)-len(omit)==7522
    rng=np.random.default_rng(42)
    tests=[groups[k][j] for k,n in SIZES.items() for j in rng.choice(pops[k],n,replace=False)]
    assert len({t['q'] for t in tests})==96
    return items,tests,pops


def affine(code,center,dims,x):
    # Preserve the original maximum side and box center. No target scale or origin.
    scale=x*(dims.max()/(dims*x).max())
    matrix=np.column_stack((np.diag(scale),center*(1-scale))).tolist()
    final=code+'\nresult=cq.Workplane("XY").newObject([result.val().transformGeometry(cq.Matrix('+repr(matrix)+'))])'
    return final,scale


def check(bridge):
    dims=np.array([40.,20.,10.])
    center=np.array([4.,7.,6.])
    code='import cadquery as cq\nresult=cq.Workplane("XY").box(40,20,10).translate((4,7,6))'
    text,scale=affine(code,center,dims,np.array([.9,1.08,.81]))
    r=phys.execute(bridge,text)
    assert r and np.allclose(r['center'],center) and np.allclose(r['dimensions'],[40,24,9])
    assert abs(r['volume']-40*24*9)<1.e-4 and np.allclose(scale,[1,1.2,.9])


def prepare(bridge,items,tests):
    feat=s.features()
    grid=np.load(s.NEW,mmap_mode='r',allow_pickle=False)
    lookup={r['id']:r for r in lines(phys.PARENT)}
    binding=digest(OUT/'protocol.json')
    def attempt(t):
        j=t['peers'][0]
        src,geom=phys.piece(j,items,lookup,feat,grid)
        prior=phys.construct(bridge,{**t,'label':'cut'},lambda _: (src,geom),{j:grid[j]})
        row=dict(original=src,cut=prior['cut'],final=prior['cut'],applied=prior['applied'],prior=prior['status'])
        if prior['status'] in ('baseline','frame'):return dict(**row,status=prior['status'])
        c,d,v,_=geom
        text,x=affine(src,c,d,np.asarray(t['stretch']))
        a=phys.execute(bridge,text)
        if not a:return dict(**row,status='invalid')
        err=float(abs(a['volume']/(v*x.prod())-1))
        drift=float(max(abs(a['dimensions']-d*x).max(),abs(a['center']-c).max())/d.max())
        row.update(volume_error=err,extent_error=drift)
        if err>.02 or drift>.002:return dict(**row,status='geometry')
        row.update(final=text,status='accepted')
        return row
    def one(k):
        dst=OUT/'blind'/f'{k:03d}.json'
        if not dst.exists():pin(dst,dict(**attempt(tests[k]),k=k,protocol=binding))
        a=read(dst)
        assert a['k']==k and a['protocol']==binding
        assert a['status']=='accepted' or a['final']==a['cut']
        return digest(dst)
    hashes=[]
    with ThreadPoolExecutor(5) as pool:
        for h in pool.map(one,range(len(tests))):
            hashes.append(h)
            phys.state('construct',len(hashes))
    pin(OUT/'sealed.json',dict(rows=hashes,protocol=binding))


def analyze(rows,pops):
    rng=np.random.default_rng(42)
    means=np.zeros(len(FIELDS))
    draws=np.zeros((10000,len(FIELDS)))
    groups={}
    for k,size in SIZES.items():
        part=[r for r in rows if r['label']==k]
        assert len(part)==size
        x=np.array([[[r[v][f] for f in FIELDS] for v in ('original','cut','final')] for r in part],float)
        assert np.isfinite(x).all() and 0<=x.min()<=x.max()<=1.000001
        if k=='unchanged':assert np.array_equal(x[:,0],x[:,1])
        diff=x[:,2]-x[:,1]
        norm=diff[:,FIELDS.index(NORM)]
        means+=pops[k]/7522*diff.mean(0)
        draws+=pops[k]/7522*diff[rng.integers(size,size=(10000,size))].mean(1)
        groups[k]=dict(n=size,population=pops[k],outcomes=dict(Counter(r['status'] for r in part)),
            norm=dict(gains=int((norm>1.e-6).sum()),losses=int((norm< -1.e-6).sum()),
                      large_losses=int((norm<-.10).sum()),delta=float(norm.mean())))
    weighted={k:dict(delta=float(means[j]),ci95=np.quantile(draws[:,j],[.025,.975]).tolist()) for j,k in enumerate(FIELDS)}
    timeouts=sum(any(t[k]['timeout'] for k in ('original','cut','final')) for t in rows)
    accepted=sum(t['status']=='accepted' for t in rows)
    ok=(not timeouts and accepted>=87 and weighted[NORM]['ci95'][0]>0 and
        all(weighted[k]['delta']>=0 for k in [RAW,SCALE,'valid_single']))
    return dict(passed=bool(ok),timeouts=timeouts,accepted=accepted,groups=groups,weighted=weighted)


def main():
    phys.OUT=OUT
    phys.state('verify')
    items,tests,pops=sample()
    phys.cp.OUT=OUT
    bridge=phys.cp.sandbox()
    assert digest(OUT/'sandbox/cad_worker_a6000.py')==digest(PRIOR/'sandbox/cad_worker_a6000.py')
    check(bridge)
    pin(OUT/'protocol.json',dict(sample=tests,seed=42,population=7522,pops=pops,source=SOURCE,
        scripts={k:digest(Path(k+'.py')) for k in ('iter73_physical','iter60_trial','iter55_cut','iter71_stretch')},
        scope='Training transfer only. Remove 192 earlier queries. Estimate extra gain over round 54. Others contribute zero.',
        procedure='Switch to the axis stretch only if the new solid is valid and dimensions and volume match the expected transform within .2% and 2%. Otherwise keep previous validated cuts or baseline.',
        gate='At least 87/96 accepted, positive weighted lower95 Norm vs round 54, Raw/Scale/single not down, no timeouts.'))
    if not (OUT/'sealed.json').exists():prepare(bridge,items,tests)
    rows,fp=phys.assess(items,tests)
    pin(OUT/'report.json',dict(n=len(tests),status='completed',scoring=fp,protocol=digest(OUT/'protocol.json'),
        seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json'),population=7522,**analyze(rows,pops)))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    os.umask(0o077)
    os.nice(13)
    for k in ('blind','scores'):(OUT/k).mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                main()
                phys.state('completed',96)
            except Exception:
                phys.state('attention_required')
                raise

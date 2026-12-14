"""Test directional support fitting on the 7714 existing training queries."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import os,fcntl,time
from pathlib import Path
import numpy as np
from bench_manifest import read,publish,digest
from iter2_joint import pin
from iter5_voxel import meshes,population
from iter54_repeat import OUT as OLD,s,summary,aligned
import iter68_stretch as stretch

OUT=OLD.parent/'axis_stretch'
SOURCE='83b0c4b1dfbb6504decd93f45d7a016ca9406900e3bf5dcafe182a12d88f7ef8'


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,at=time.time(),pid=os.getpid(),
            start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def setup():
    assert digest(OLD/'report.json')==SOURCE
    assert digest(OLD/'blind.json')==read(OLD/'report.json')['blind']
    assert digest(s.NEW)==read(s.D/'report.json')['grid']['grid']
    items,train,held=population()
    pairs=[(x['q'],x['candidate']) for x in read(OLD/'blind.json')['rows']]
    ix=sorted({k for pair in pairs for k in pair})
    assert len(pairs)==7714 and len({q for q,j in pairs})==7714 and all(q!=j for q,j in pairs)
    assert set(ix)<=set(train) and set(ix).isdisjoint(held)
    return items,pairs,ix


def build(items,pairs,ix,grid):
    features=s.features()
    def mask(i):return features[i,0]
    def width(i):return i,stretch.widths(items[i],mask(i))
    observations={}
    with ThreadPoolExecutor(5) as pool:
        for k,w in pool.map(width,ix):
            observations[k]=w
            if len(observations)%500==0:state('widths',len(observations))
    by=defaultdict(list)
    for query,j in pairs:by[j].append(query)
    def solve(src):
        j,blob=src
        p=stretch.original(blob,mask(j))
        old=stretch.measure(p)
        if old is None or not np.array_equal(old,grid[j]):
            return {i:('replay',None,None,None) for i in by[j]}
        jac=stretch.spans(p)
        a=observations[j]
        def pick(i):
            t=observations[i]
            x=stretch.fit(jac,t,a)
            if x is None:return 'range',None,None,None
            if not stretch.accept(jac,stretch.spans(p*x),t,a):return 'views',None,None,None
            z=stretch.measure(p*x)
            if z is None:return 'mesh',None,None,None
            if np.array_equal(z,old):return 'unchanged',None,None,None
            ctrl=stretch.measure(p*np.roll(x,1))
            return 'used',x.tolist(),z,ctrl
        return {i:pick(i) for i in by[j]}
    changes={}
    from itertools import islice
    source=meshes(items,sorted(by))
    with ThreadPoolExecutor(5) as pool:
        while batch:=list(islice(source,80)):
            for ans in pool.map(solve,batch):changes.update(ans)
            state('fit',len(changes))
    assert len(changes)==len(pairs)
    rows=[dict(q=i,candidate=j,status=changes[i][0],stretch=changes[i][1],control_ok=changes[i][3] is not None)
          for i,j in pairs]
    npz=OUT/'variants.npz'
    subset=[i for i,j in pairs if changes[i][1] is not None]
    assert subset
    with npz.open('xb') as f:
        np.savez(f,ids=subset,fit=np.stack([changes[i][2] for i in subset]),
                 cycle=np.stack([changes[i][3] if changes[i][3] is not None else grid[j] for i,j in pairs if changes[i][1] is not None]))
    pin(OUT/'blind.json',dict(protocol=digest(OUT/'protocol.json'),rows=rows,cache=digest(npz)))


def assess(pairs,grid):
    blind=read(OUT/'blind.json')
    assert digest(OUT/'protocol.json')==blind['protocol'] and digest(OUT/'variants.npz')==blind['cache']
    assert pairs==[(r['q'],r['candidate']) for r in blind['rows']]
    with np.load(OUT/'variants.npz',allow_pickle=False) as z:
        ix={i:k for k,i in enumerate(z['ids'].tolist())}
        fit,cycle=z['fit'],z['cycle']
    assert ix.keys()=={r['q'] for r in blind['rows'] if r['status']=='used'}
    fixed,scaled=[],[]
    for start in range(0,len(pairs),24):
        if start%600==0:state('score',start)
        batch=pairs[start:start+24]
        t=grid[[i for i,j in batch]].astype(float)/255
        c=grid[[j for i,j in batch]]
        g=np.stack([[v,fit[ix[i]],cycle[ix[i]]] if i in ix else [v,v,v] for (i,j),v in zip(batch,c,strict=True)]).astype(float)/255
        fixed.extend(s.train.agreement(t,g))
        scaled.extend(aligned(t,g))
    metrics={}
    for kind,a in [('fixed',fixed),('aligned',scaled)]:
        base,new,ctrl=np.asarray(a).T
        assert abs(base.mean()-read(OLD/'report.json')['metrics'][kind]['over_original']['old'])<1.e-8
        metrics[kind]=dict(gain=summary(base,new),cycle=summary(base,ctrl),over_cycle=summary(ctrl,new))
    passed=all(v['gain']['delta']>=.010 and min(v[m]['ci95'][0] for m in ('gain','over_cycle'))>0 for v in metrics.values())
    pin(OUT/'report.json',dict(status='completed',n=len(pairs),passed=bool(passed),protocol=blind['protocol'],
        blind=digest(OUT/'blind.json'),counts=dict(Counter(r['status'] for r in blind['rows'])),
        control_fallback=len(ix)-sum(r['control_ok'] for r in blind['rows']),metrics=metrics))


def run():
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    state('verify')
    stretch.check()
    items,pairs,ix=setup()
    pin(OUT/'protocol.json',dict(n=len(pairs),source=SOURCE,script=digest(Path(__file__)),
        inputs={f:digest(Path(f+'.py')) for f in ['iter68_stretch','iter39_align','iter32_grid','iter5_voxel']},
        scope='Same train-only 7714 pairs. No CAD labels of the query in selection. Grid metrics only.',
        rule='12 caliper widths in each ordered image. Differential fit views 1-6, >10% mean absolute residual reduction on both fit and 0+7, all scales .70-1.30. Revoxelize source mesh.',
        gate='Both proxy gains >=.010 and each bootstrap lower95 above 0 vs unchanged and cycled axes. No automatic promotion.'))
    grid=np.load(s.NEW,mmap_mode='r',allow_pickle=False)
    if not (OUT/'blind.json').exists():
        state('images')
        build(items,pairs,ix,grid)
    assess(pairs,grid)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(14)
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                state('completed',7714)
            except Exception:
                state('attention_required')
                raise

"""Measure the same geometric attributes for generated and retrieved Dev60 programs."""
import os, fcntl, inspect, importlib.util
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from bench_manifest import digest, lines, read, write, MAN
from iter9_neighbors import models, I, DEV, BANK, ix, pin, sha, rank, evaluate
from iter6_rerank import INPUT, STORE, choose

OUT=I/'rank_geometry_all_dev'


def geometry(shape,report,cq):
    import numpy as np
    dims=np.sort(np.asarray(report['dimensions'],float))
    v=report['volume']
    inertia=np.array(cq.Shape.matrixOfInertia(shape),float)/v
    eigen=np.linalg.eigvalsh(np.eye(3)*(np.trace(inertia)*.5)-inertia)
    if eigen.min()< -1.e-5*dims[2]**2:return None
    a=np.array([v/dims.prod(),dims[0]/dims[2],dims[1]/dims[2],2*v/shape.Area()/dims[0],
                *np.sqrt(12*np.maximum(eigen,0))/dims[2]])
    return a.tolist() if np.isfinite(a).all() and 0<a[0]<=1.0001 else None


def sandbox():
    src=Path(__file__).resolve().parent/'geometry_sandbox'
    private=OUT/'sandbox'
    bridge=private/'cad_worker_bridge.py'
    worker=private/'cad_worker_a6000.py'
    old=(src/worker.name).read_text()
    line='            report = describe(shape)\n'
    assert old.count(line)==old.count('def main():\n')==1
    extra='            if report["valid"]:\n                report["geom7"] = geometry(shape,report,cq)\n'
    body=old.replace('def main():\n',inspect.getsource(geometry)+'\n\ndef main():\n').replace(line,line+extra)
    compile(body,worker.name,'exec')
    write(worker,body.encode(),immutable=True)
    write(bridge,(src/bridge.name).read_bytes(),immutable=True)
    spec=importlib.util.spec_from_file_location('geom7_bwrap',bridge)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def measure(bridge,code):
    key=sha(code)
    path=OUT/'measurements'/(key+'.json')
    if not path.exists():
        result=bridge.sandbox_run(dict(exec_render=True,render_views=False,code=code,cand_timeout=90),timeout=130)
        assert result['ok'] and result['report']['valid_single']
        pin(path,dict(sha=key,g=result['report']['geom7']))
    rec=read(path)
    assert rec['sha']==key
    return rec['g']


def prepare():
    bridge=sandbox()
    cube=measure(bridge,'import cadquery as cq\nresult=cq.Workplane("XY").box(10,10,10)')
    assert np.allclose(cube,[1,1,1,1/3,1,1,1],atol=1.e-6)
    box=measure(bridge,'import cadquery as cq\nresult=cq.Workplane("XY").box(10,20,40).translate((80,5,-10))')
    assert np.allclose(box,[1,.25,.5,4/7,.25,.5,1],atol=1.e-6)
    db,median=models()
    source=read(INPUT/'sealed.json')
    assert read(INPUT/'report.json')['seal']==digest(INPUT/'sealed.json')
    assert source['protocol']==digest(INPUT/'protocol.json')
    proto=read(INPUT/'protocol.json')
    assert proto['source']==digest(DEV/'sealed.json') and proto['queries']==digest(MAN/'image_dev.jsonl')
    assert read(BANK/'protocol.json')['sources'][0]==digest(DEV/'admitted.json')
    assert digest(BANK/'retrieved.json')==read(BANK/'report.json')['retrieved']
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),fit=digest(rank.OUT/'sealed.json'),
        blind=digest(DEV/'sealed.json'),inputs=digest(INPUT/'sealed.json'),choice=digest(Path('iter6_rerank.py')),
        worker=digest(OUT/'sandbox/cad_worker_a6000.py'),bridge=digest(OUT/'sandbox/cad_worker_bridge.py'),
        measurement='geom7 from same sandbox for all. At least 95% neighbors within .02 on every channel. Missing group retains incumbent.',
        policy='same reg -.05 and predicted margin +.020 in all arms, nonzero rotation on distinct programs, seed42',
        gate='positive lower95; gain >=.01 over current, above vision and shuffled; no validity loss or timeout'))
    peers=read(DEV/'admitted.json')['neighbors']
    goods=read(BANK/'retrieved.json')
    jobs={}
    truth={}
    for row in read(DEV/'sealed.json'):
        i=row['id']
        f=DEV/'blind'/(i+'.json')
        assert digest(f)==row['sha']
        d=read(f)
        for k,h in source['groups'][i]['keys'].items():
            assert sha(d['codes'][k])==h
            jobs[h]=d['codes'][k]
            if k.startswith('neighbor'):truth[h]=goods[peers[i][int(k[8:])]['id']]
    assert len(jobs)==297
    with ThreadPoolExecutor(max_workers=5) as pool:
        g=dict(zip(jobs,pool.map(lambda k:measure(bridge,jobs[k]),jobs)))
    pin(OUT/'shapes.json',g)
    err=np.array([np.abs(np.subtract(g[h],v)) if v and g[h] else np.ones(7) for h,v in truth.items()])
    rate=float((err.max(1)<=.02).mean())
    pin(OUT/'check.json',dict(n=len(err),within02=rate,p95=np.quantile(err,.95,axis=0).tolist(),
        missing=sum(x is None for x in g.values()),shapes=digest(OUT/'shapes.json'),passed=rate>=.95))
    assert rate>=.95
    return source,g,db


def pick(img,group,records,shapes,db,rng):
    before=group['winner']
    kept={k:before for k in ['original',*rank.MODES]}
    if not group['consistent'] or any(shapes[h] is None for h in group['keys'].values()):return kept
    keys={before:group['keys'][before]}
    for k,h in group['keys'].items():
        if h not in keys.values():keys[k]=h
    if len(keys)<2:return kept
    x=np.stack([ix.query(img)[0]]*len(keys))
    y=[]
    reg={}
    for k,h in keys.items():
        f=STORE/(h+'.npy')
        rec=records[h]
        assert rec['file']==digest(f) and rec['ok'] and rec['id']==img['id'] and rec['code']==h
        y.append(np.load(f,allow_pickle=False))
        reg[k]=rec['reg']
    y=np.stack(y)
    vis,first=rank.base.signals(x,y)
    a,b=x.astype('float32'),y.astype('float32')
    agree=(a*b).sum(2)/((a*a+b*b-a*b).sum(2)+1.e-8)
    assert np.allclose(first,agree@[.55,.30,.15],atol=.0001)
    g=np.array([shapes[h] for h in keys.values()])
    for name,model in db.items():
        props=np.roll(g,int(rng.integers(1,len(g))),axis=0) if name=='shuffled' else g
        feats=rank.design(vis[None].astype(float),props[None],agree[None].astype(float),'vision' if name=='vision' else 'matched')
        pred=rank.base.predict(feats,model)[0]
        assert np.isfinite(pred).all()
        kept[name]=choose(before,dict(zip(keys,pred.tolist())),reg)
    return kept


def run():
    src,shapes,db=prepare()
    rng=np.random.default_rng(42)
    choices={m['id']:pick(m,src['groups'][m['id']],src['values'],shapes,db,rng) for m in lines(MAN/'image_dev.jsonl')}
    assert len(choices)==60
    pin(OUT/'sealed.json',choices)
    evaluate(OUT)


if __name__=='__main__':
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():run()

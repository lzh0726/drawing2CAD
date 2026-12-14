"""Dev diagnostic: evaluate overlap by direct solid point classification instead of mesh or boolean."""
from pathlib import Path
import base64,os,sys,fcntl
from concurrent.futures import ThreadPoolExecutor
from bench_manifest import read,digest,write
from iter2_joint import pin,sha,RAW,SCALE,NORM
import iter97_cases as sources
import iter72_audit as audit

OUT=sources.OUT.parent/'symmetric_points'
BASE=Path('/data/lzh/vllm_rft')
BOX=Path('point_check_98').resolve()
SOURCE='25ee4e1a0626272677d308df4badb1d71b3179b4f9f01efed9e32c14f60dee92'

PROBE="""
def classified(a,b):
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_State as T
    from OCP.gp import gp_Pnt
    import random
    solids=[s.Solids() for s in (a,b)]
    assert all(len(z)==1 for z in solids)
    tests=[BRepClass3d_SolidClassifier(z[0].wrapped) for z in solids]
    box=[s.BoundingBox() for s in (a,b)]
    low=[min(getattr(x,k+'min') for x in box) for k in 'xyz']
    high=[max(getattr(x,k+'max') for x in box) for k in 'xyz']
    rng=random.Random(42)
    counts=[0]*4
    uncertain=0
    for _ in range(12288):
        pt=gp_Pnt(*(rng.uniform(l,h) for l,h in zip(low,high)))
        for t in tests:t.Perform(pt,1.e-8)
        states=[t.State() for t in tests]
        if not all(s in (T.TopAbs_IN,T.TopAbs_OUT) for s in states):
            uncertain+=1
            continue
        counts[int(states[0]==T.TopAbs_IN)+2*int(states[1]==T.TopAbs_IN)]+=1
    n=sum(counts[1:])
    assert n>0
    volume=math.prod(h-l for h,l in zip(high,low))
    occ=[float(s.Volume()) for s in (a,b)]
    inferred=[volume*(counts[k]+counts[3])/sum(counts) for k in (1,2)]
    info=dict(counts=counts,n=n,hits=counts[3],iou=counts[3]/n,unknown=uncertain,
              sample_volume=inferred,solid_volume=occ)
    try:
        joint=a.intersect(b)
        value=float(joint.Volume())
        info['boolean']=dict(common=value if math.isfinite(value) else None,solids=len(joint.Solids()),valid=bool(joint.isValid()))
    except Exception as exc:
        info['boolean']=dict(error=type(exc).__name__)
    return info


def by_points(pred,truth,cq):
    import numpy as np
    def scaled(obj):
        vals=np.linalg.eigvalsh(np.array(cq.Shape.matrixOfInertia(obj),dtype=np.float64))
        scale=float(np.sqrt(np.abs(vals).sum()/cq.Shape.computeMass(obj)))
        return obj.translate(-cq.Shape.centerOfMass(obj)).scale(1./scale)
    return dict(raw=classified(pred,truth),scale=classified(scaled(pred),scaled(truth)))
"""


def install():
    worker,bridge=BASE/'cad_worker_a6000.py',BASE/'cad_worker_bridge.py'
    assert digest(worker)=='e01d4ba71fff9782e364c5ad81801a50ff45ec1df0d9e7e555335d6cb1a9fa8d'
    assert digest(bridge)=='5ca653c714fa408e82fc18fa7fbb3f9a8b75df7a72bd4c296c810ac551617681'
    body=worker.read_text()
    mark='report["metrics"] = compare_shapes(shape, truth, cq)'
    assert body.count(mark)==1 and body.count('def main():')==1
    body=body.replace(mark,'report["points"] = by_points(shape, truth, cq)').replace('def main():',PROBE+'\ndef main():')
    compile(body,worker.name,'exec')
    assert BOX.parent==Path('/data/lzh/cad_evoopt_v1') and BOX==Path.cwd()/'point_check_98'
    write(BOX/worker.name,body.encode(),immutable=True)
    write(BOX/bridge.name,bridge.read_bytes(),immutable=True)
    sys.path.insert(0,str(BOX))
    import cad_worker_bridge as api
    assert Path(api.__file__).resolve().parent==BOX
    return api


def run():
    assert digest(sources.OUT/'report.json')==SOURCE
    prev=read(sources.OUT/'report.json')
    api=install()
    jobs=[j for j in sources.tasks() if j[0].startswith('127320d8')]
    assert len(jobs)==2 and {j[1] for j in jobs}=={'neighbor0','base'}
    pin(OUT/'protocol.json',dict(source=SOURCE,script=digest(Path(__file__)),worker=digest(BOX/'cad_worker_a6000.py'),
        seed=42,draws=12288,poses=['raw','scale'],scope='Cross-check only the largest apparent missed Dev60 win. Diagnostic, never substitute scores.'))
    def one(job):
        i,k,path,score,code,_=job
        log=OUT/(k+'.json')
        ref=next(z for z in prev['details'] if z['arm']==k and z['case']==i[:8])
        f=sources.OUT/'measurements'/i/(k+'.json')
        assert digest(f)==ref['receipt'] and read(f)['ref']==digest(path) and read(f)['code']==sha(code)
        assert ref['official']==[score[RAW],score[SCALE],score[NORM]]
        if not log.exists():
            raw=api.sandbox_run(dict(code=code,truth_b64=base64.b64encode(path.read_bytes()).decode()),timeout=600)
            assert raw['valid_single'] and 'points' in raw
            pin(log,dict(arm=k,case=i[:8],code=sha(code),ref=digest(path),points=raw['points']))
        data=read(log)
        assert data['ref']==digest(path) and data['code']==sha(code)
        for v in data['points'].values():
            assert sum(v['counts'])+v['unknown']==12288 and v['n']==sum(v['counts'][1:])
            assert v['hits']==v['counts'][3] and v['iou']==v['hits']/v['n']
        return dict(arm=k,official=ref['official'],points=data['points'],receipt=digest(log))
    with ThreadPoolExecutor(2) as pool:rows=list(pool.map(one,jobs))
    pin(OUT/'report.json',dict(status='completed',n=2,case='127320d8',protocol=digest(OUT/'protocol.json'),checks=rows))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(14)
    audit.OUT=OUT
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                audit.state('measure')
                run()
                audit.state('completed',2)
            except Exception:
                audit.state('attention_required')
                raise

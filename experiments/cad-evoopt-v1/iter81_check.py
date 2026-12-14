"""Pure training replay and synthetic geometry checks, no development or test geometry."""
import os,fcntl
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from bench_manifest import digest,read
from iter11_pose import verify,rotation,transform
from iter11_datum import offset
from iter55_cut import execute
from iter68_stretch import RAYS,widths
from iter73_physical import pin,phys,s,setup
from iter77_datum import geometry
from iter79_large import SRC,SOURCE,active
import iter81_axes as axes

OUT=SRC.parent/'axis_preflight'


def synthetic(bridge):
    verify()
    p=np.random.default_rng(42).normal(size=(73,3))*[4.,2.,1.]
    def direct(points):
        return np.ptp(points@RAYS.transpose(0,2,1),axis=1)
    orig=direct(p)
    assert len(np.unique(orig.round(6)))>30
    c=np.array([18.,0.,-2.])
    d=np.array([36.,16.,4.])
    xyz=np.indices((32,)*3).reshape(3,-1)
    grid=np.arange(32**3).reshape((32,)*3)
    def run(k):
        r=rotation(k)
        err=float(np.max(abs(direct(p@r.T)-axes.rotated(orig,k))))
        assert err<1.e-10
        dest=(r@(xyz-15.5)+15.5).astype(int)
        assert np.array_equal(axes.vote.orient(grid,k)[tuple(dest)],grid.ravel())
        dims=abs(r)@d
        shift,_=offset(k,d,c)
        center=r@c+shift
        source='import cadquery as cq\nresult=cq.Workplane("XY").box(36,16,4).translate((18,0,-2))'
        raw=transform(source,k)+'\nresult = result.translate('+repr(tuple(shift.tolist()))+')'
        x=abs(r)@np.array([1.,1.20,.8])
        text,z,move=axes.program(raw,(center,dims,36*16*4,0),x)
        after=execute(bridge,text)
        assert after and np.allclose(x,z) and np.allclose(after['dimensions'],dims*x,atol=1.e-5)
        assert np.allclose(after['center'],(c/d)*dims*x,atol=1.e-5)
        assert abs(after['volume']/(d.prod()*x.prod())-1)<1.e-6
        return err
    with ThreadPoolExecutor(4) as pool:errors=list(pool.map(run,range(24)))
    return dict(turns=len(errors),directions=24*8*12,max_error=max(errors),voxel_positions=24*32**3)


def replay():
    assert digest(SRC/'report.json')==SOURCE
    assert digest(SRC/'sealed.json')==read(SRC/'report.json')['seal']
    rows=read(SRC/'sealed.json')['rows']
    assert len(rows)==1375
    tests=[]
    for label in ['cut','proposed','small']:
        batch=[v for v in rows if ('small' if not active(v) else 'cut' if v['cut'] else 'proposed')==label]
        tests.extend((label,v) for v in batch[:16])
    assert len(tests)==48
    items,_,_=setup()
    src={items[t['j']]['id']:axes.ix.query(items[t['j']])[1] for _,t in tests}
    assets=axes.sources(src)
    model=axes.vote.predictors()
    features=s.features()
    grid=np.load(s.NEW,mmap_mode='r',allow_pickle=False)
    status=Counter()
    for start in range(0,len(tests),12):
        part=tests[start:start+12]
        est=axes.vote.predict(model,features[[t['q'] for _,t in part]])
        for (label,t),a,b in zip(part,*est,strict=True):
            q,j=t['q'],t['j']
            asset=assets[items[j]['id']]
            assert np.array_equal(asset[1],features[j,0]) and np.array_equal(asset[2],widths(items[j],features[j,0]))
            c,d=geometry(asset[0])
            key,x=axes.proposal(asset,0,grid[j],(c,d,None,None),widths(items[q],features[q,0]),(a,b))
            assert key==label
            if x is not None:assert np.allclose(x,t['stretch'],atol=1.e-10,rtol=0)
            status[key]+=1
        phys.state('replay',sum(status.values()))
    return dict(status)


def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    phys.cp.OUT=OUT
    bridge=phys.cp.sandbox()
    assert digest(OUT/'sandbox/cad_worker_a6000.py')==digest(OUT.parent/'stretch_physical/sandbox/cad_worker_a6000.py')
    pin(OUT/'protocol.json',dict(scope='24 synthetic rotations plus 48 frozen training-only proposals. Require exact direction and volume checks, all 48 matching decisions.',
        source=SOURCE,scripts={k:digest(Path(k+'.py')) for k in ('iter81_axes','iter81_check','iter66_voted','iter11_pose','iter11_datum','iter68_stretch','iter71_stretch','iter73_physical','iter77_datum','iter79_large')}))
    phys.state('rotations')
    checks=synthetic(bridge)
    phys.state('replay')
    seen=replay()
    assert seen==dict(cut=16,small=16,proposed=16)
    pin(OUT/'report.json',dict(n=72,status='completed',passed=True,protocol=digest(OUT/'protocol.json'),
        synthetic=checks,training_replay=seen))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(13)
    phys.OUT=OUT
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                main()
                phys.state('completed',72)
            except Exception:
                phys.state('attention_required')
                raise

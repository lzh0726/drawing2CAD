"""Training-only audit. Identify distortion of complete cylindrical faces in trial 73."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os,fcntl,inspect
import numpy as np
from bench_manifest import RUN,digest,read
from iter2_joint import pin
from iter55_cut import execute
import center_probe as cp
import iter60_trial as phys

ROOT=RUN/'iteration2'
BASE=ROOT/'stretch_physical'
OUT=ROOT/'round_features_v3'
SEAL='7d319745475ec8b460d8f484fbe039d7730c641b10eead06821aaa9db97dce13'


def round_features(shape):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    import cadquery as cq
    from math import pi
    faces=[]
    for face in shape.Faces():
        if face.geomType()!='CYLINDER':continue
        ad=BRepAdaptor_Surface(face.wrapped)
        if ad.LastUParameter()-ad.FirstUParameter()<2*pi-1.e-5:continue
        cyl=ad.Cylinder()
        p=cq.Vector(*ad.Value((ad.FirstUParameter()+ad.LastUParameter())/2,(ad.FirstVParameter()+ad.LastVParameter())/2).Coord())
        outward=face.normalAt(p).dot(p-cq.Vector(*cyl.Location().Coord()))/cyl.Radius()
        assert abs(abs(outward)-1)<1.e-5
        faces.append(dict(axis=list(cyl.Axis().Direction().Coord()),inner=outward<0,
                          radius=cyl.Radius()))
    return dict(area=float(shape.Area()),cylinders=faces)


def sandbox():
    old=cp.patch_worker
    def patch(src):
        body=old(src)
        key='            report = describe(shape)\n'
        assert body.count(key)==body.count('def main():\n')==1
        body=body.replace('def main():\n',inspect.getsource(round_features)+'\n\ndef main():\n')
        return body.replace(key,key+'            if report["valid"] and solid_count==1:report.update(round_features(shape))\n')
    cp.OUT=OUT
    cp.patch_worker=patch
    try:return cp.sandbox()
    finally:cp.patch_worker=old


def ratio(x,axis):
    # Principal diameters of the image of a circle in the plane normal to axis.
    n=np.asarray(axis)
    assert abs(n@n-1)<1.e-6
    a,b,_=np.linalg.svd(np.diag(x)@(np.eye(3)-np.outer(n,n)),compute_uv=False)
    return float(a/b)


def test(b):
    t='import cadquery as cq\nresult=cq.Workplane("XY").box(24,36,8).faces(">Z").workplane().hole(5)'
    f=execute(b,t)
    assert f and len(f['cylinders'])==1
    c=f['cylinders'][0]
    assert c['inner'] and abs(c['radius']-2.5)<1.e-7
    assert abs(ratio([1,1.2,.5],c['axis'])-1.2)<1.e-7
    assert abs(ratio([1,1,.5],c['axis'])-1)<1.e-7
    g=execute(b,'import cadquery as cq\nresult=cq.Workplane("YZ").circle(3).extrude(5)')
    assert len(g['cylinders'])==1 and not g['cylinders'][0]['inner']
    assert abs(ratio([.5,1,1],g['cylinders'][0]['axis'])-1)<1.e-7


def audit():
    assert digest(BASE/'sealed.json')==SEAL
    frozen=read(BASE/'sealed.json')
    assert frozen['protocol']==digest(BASE/'protocol.json')
    picks=read(BASE/'protocol.json')['sample']
    assert len(picks)==len(frozen['rows'])==96
    bridge=sandbox()
    test(bridge)
    pin(OUT/'protocol.json',dict(seal=SEAL,script=digest(Path(__file__)),worker=digest(OUT/'sandbox/cad_worker_a6000.py'),
        definition='Full cylindrical faces only. Inward normals indicate bores. Measure geometric ellipse diameter ratio from plane singular values. No inference for partial arcs.',
        thin='Proxy 2*volume/(area*longest side) < 0.10. No direct wall thickness labels.',
        decision='Measure only. Check the effect of not making any stretch with a >2% distortion of a full cylinder.'))
    def probe(k):
        path=BASE/'blind'/f'{k:03d}.json'
        assert digest(path)==frozen['rows'][k]
        row=read(path)
        assert row['k']==k and row['protocol']==frozen['protocol']
        if row['status']!='accepted':return dict(k=k,accepted=False)
        dst=OUT/'features'/path.name
        if not dst.exists():
            f=execute(bridge,row['original'])
            assert f is not None
            x=picks[k]['stretch']
            for c in f['cylinders']:c['ratio']=ratio(x,c['axis'])
            pin(dst,dict(k=k,accepted=True,thinness=2*f['volume']/f['area']/max(f['dimensions']),cyl=f['cylinders']))
        return read(dst)
    data=[]
    with ThreadPoolExecutor(4) as pool:
        for v in pool.map(probe,range(96)):
            assert len(data)==v['k']
            data.append(v)
            phys.state('cylinders',len(data))
    pin(OUT/'features.json',data)
    rows=[v for v in data if v['accepted']]
    def count(inward):
        m=np.array([max([c['ratio'] for c in v['cyl'] if c['inner'] or not inward],default=0.) for v in rows])
        return {k:int((m>r).sum()) for k,r in [('any',0),('distorted',1.000001),('over2',1.02),('over10',1.1)]}
    pin(OUT/'report.json',dict(status='completed',protocol=digest(OUT/'protocol.json'),features=digest(OUT/'features.json'),
       n=len(data),measured=len(rows),thin=sum(r['thinness']<.1 for r in rows),round=count(False),bore=count(True)))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(13)
    phys.OUT=OUT
    (OUT/'features').mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                phys.state('smoke')
                audit()
                phys.state('completed',96)
            except Exception:
                phys.state('attention_required')
                raise

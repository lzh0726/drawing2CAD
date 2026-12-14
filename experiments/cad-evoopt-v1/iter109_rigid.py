"""Additional blind rigid-motion check. No references, selection or scoring here."""
from pathlib import Path
from bench_manifest import digest
from bench_manifest import write
import importlib.util, numpy as np
def measure_bridge(dest):
    src=Path("geometry_sandbox")
    p=src/'cad_worker_a6000.py'
    b=src/'cad_worker_bridge.py'
    assert digest(p)=='73f48fe87b0eb1b0c08aa5bf6a2024381aec3b0208850d6a3da248aae5932113'
    assert digest(b)=='5ca653c714fa408e82fc18fa7fbb3f9a8b75df7a72bd4c296c810ac551617681'
    token='            report = describe(shape)\n'
    text=p.read_text()
    assert text.count(token)==1
    body="""            if request.get("support"):
                from OCP.Bnd import Bnd_Box
                from OCP.BRepBndLib import BRepBndLib
                box=Bnd_Box()
                BRepBndLib.AddOptimal_s(shape.wrapped,box,False,False)
                report['optimal']=list(box.Get())
                com=cq.Shape.centerOfMass(shape)
                report['com']=list(com.toTuple())
                report['area']=shape.Area()
                report['topo']=[len(shape.Vertices()),len(shape.Edges()),len(shape.Faces())]
                span=4*max(report['dimensions'])
                axis_center=report['center']
                support=[]
                for sign in (-1,1):
                    for axis in range(3):
                        n=[0,0,0]
                        n[axis]=sign
                        origin=list(axis_center)
                        origin[axis]+=sign*span
                        plane=cq.Face.makePlane(span*2,span*2,tuple(origin),tuple(n))
                        support.append(origin[axis]-sign*shape.distance(plane))
                report['support']=support
"""
    write(dest/p.name,text.replace(token,token+body).encode(),immutable=True)
    write(dest/b.name,b.read_bytes(),immutable=True)
    spec=importlib.util.spec_from_file_location("supplement_bwrap",dest/b.name)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def verify(proof):
    a,b=proof['pair']
    r=np.asarray(proof['matrix'])
    delta=np.asarray(proof['delta'])
    assert np.array_equal(r.T@r,np.eye(3)) and np.linalg.det(r)==1
    assert a['valid_single'] and b['valid_single'] and a['topo']==b['topo']
    for key in ['area','volume']:
        assert min(a[key],b[key])>0 and np.isclose(a[key],b[key],rtol=1.e-6)
    x,y=[np.array(q['support']).reshape(2,3) for q in (a,b)]
    lengths=x[1]-x[0]
    assert min(lengths)>0 and np.isfinite([x,y]).all()
    assert np.allclose(y[1]-y[0],abs(r)@lengths,rtol=1.e-5,atol=1.e-5)
    for u,v in [(x.mean(0),y.mean(0)),(a['com'],b['com'])]:
        assert np.allclose(v,r@u+delta,atol=1.e-5*lengths.max())

def datum(route,bridge,probe,entry,record):
    # The transform, datum and original tolerances follow iter20_select.datum.
    src=route.training_code(entry)
    k=entry['turn']
    code=route.transform(src,k) if k else src
    assert record['source']==route.sha(src) and record['turn']==k and record['sha']==route.sha(code)
    dims,center,v=route.frame(bridge,src)
    delta,_=route.offset(k,dims,center)
    if np.linalg.norm(delta)>=1.e-6*dims.max():
        code+='\nresult = result.translate('+repr(tuple(delta.tolist()))+')'
    length,bbox,vol=route.frame(bridge,code)
    r=route.rotation(k)
    assert np.isclose(v,vol,rtol=1.e-6)
    if np.allclose(length,abs(r)@dims,rtol=1.e-5,atol=1.e-5) and np.allclose(
            bbox,r@center+delta,atol=1.e-5*dims.max()):
        return code,{}
    pair=[]
    for program,d,c,w in [(src,dims,center,v),(code,length,bbox,vol)]:
        item=probe.sandbox_run(dict(exec_render=True,code=program,render_views=False,
                                    support=True,cand_timeout=90),timeout=130)
        q=item['report']
        assert item['ok'] and q['valid_single'] and q['solid_count']==1
        assert np.allclose(q['dimensions'],d) and np.allclose(q['center'],c) and np.isclose(q['volume'],w)
        pair.append({k:q[k] for k in ('dimensions','center','support','com','area','volume','topo','valid_single')})
    proof=dict(source=route.sha(src),sha=route.sha(code),turn=k,matrix=r.tolist(),delta=delta.tolist(),pair=pair)
    verify(proof)
    return code,dict(rigid=proof)

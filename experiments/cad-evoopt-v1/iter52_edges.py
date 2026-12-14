"""Measure the same solid before/after rotation with a fixed parametric edge sample."""
from pathlib import Path
import importlib.util
from iter52_pool import OUT,read,digest,pin
from bench_manifest import write


def instrument():
    src=OUT/'paired_rotation'
    dst=OUT/'rotation_edges'
    assert digest(src/'cad_worker_a6000.py')=='04e787a35cca81c644dbceb468aa8a5071ce80effc913afcc0649c666cfd5bf0'
    w=(src/'cad_worker_a6000.py').read_text()
    marker='    vol = float(shape.Volume())\n'
    assert w.count(marker)==1
    w=w.replace(marker,"""    def coords():
        for edge in shape.Edges():
            curve=edge._geomAdaptor()
            a,b=curve.FirstParameter(),curve.LastParameter()
            for i in range(1025):
                z=curve.Value(a+(b-a)*(i/1024))
                yield (z.X(),z.Y(),z.Z())
    axes=list(zip(*coords()))
    edges=[min(ax) for ax in axes]+[max(ax) for ax in axes]
    dims=[edges[k+3]-edges[k] for k in range(3)]
    center=[(edges[k+3]+edges[k])*.5 for k in range(3)]
"""+marker)
    compile(w,'cad_worker_a6000.py','exec')
    write(dst/'cad_worker_a6000.py',w.encode(),immutable=True)
    f=dst/'cad_worker_bridge.py'
    write(f,(src/f.name).read_bytes(),immutable=True)
    spec=importlib.util.spec_from_file_location('rotation_edges',f)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

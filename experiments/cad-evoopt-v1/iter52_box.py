"""Measure the same solid before/after rotation with a geometry-only box."""
from pathlib import Path
import importlib.util
from iter52_pool import OUT,read,digest,pin
from bench_manifest import write


def instrument():
    src=OUT/'paired_rotation'
    dst=OUT/'rotation_box'
    assert digest(src/'cad_worker_a6000.py')=='04e787a35cca81c644dbceb468aa8a5071ce80effc913afcc0649c666cfd5bf0'
    w=(src/'cad_worker_a6000.py').read_text()
    marker='    vol = float(shape.Volume())\n'
    assert w.count(marker)==1
    w=w.replace(marker,"""    from OCP.BRepBndLib import BRepBndLib
    from OCP.Bnd import Bnd_Box
    box=Bnd_Box()
    BRepBndLib.AddOptimal_s(shape.wrapped,box,False,False)
    edges=box.Get()
    dims=[edges[k+3]-edges[k] for k in range(3)]
    center=[(edges[k+3]+edges[k])*.5 for k in range(3)]
"""+marker)
    compile(w,'cad_worker_a6000.py','exec')
    write(dst/'cad_worker_a6000.py',w.encode(),immutable=True)
    f=dst/'cad_worker_bridge.py'
    write(f,(src/f.name).read_bytes(),immutable=True)
    spec=importlib.util.spec_from_file_location('rotation_bounds',f)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

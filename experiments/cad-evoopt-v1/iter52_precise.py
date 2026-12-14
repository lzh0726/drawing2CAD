"""Check solid volume under rotation with tolerance-controlled quadrature."""
import importlib.util
from pathlib import Path
from bench_manifest import write,digest
import iter52_pool as pool


def bridge():
    src=Path('geometry_sandbox')
    dst=pool.OUT/'quadrature'
    m='    vol = float(shape.Volume())\n'
    raw=(src/'cad_worker_a6000.py').read_text()
    assert raw.count(m)==1
    raw=raw.replace(m,"""    loose = float(shape.Volume(1.e-8))
    vol = float(shape.Volume(1.e-10))
    assert vol > 0 and abs(loose-vol) <= 1.e-7*vol
""")
    compile(raw,'cad_worker_a6000.py','exec')
    write(dst/'cad_worker_a6000.py',raw.encode(),immutable=True)
    f=dst/'cad_worker_bridge.py'
    write(f,(src/f.name).read_bytes(),immutable=True)
    spec=importlib.util.spec_from_file_location('quadrature_check',f)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

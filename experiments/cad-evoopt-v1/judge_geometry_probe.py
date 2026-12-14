"""Independent checks of the largest paired losses. Report original and diagnostic scores separately."""
import base64
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from bench_manifest import SIM, RUN, ROOT, read, publish
from judge_pair_voxels import OUT, records, sha
from stage0_calibrate import loadmod
import sys


def geometry_probe(pred, truth, cq):
    import numpy as np
    def stats(s):
        b = describe(s)
        d = b['dimensions']
        scale = (np.abs(np.linalg.eigvalsh(np.array(cq.Shape.matrixOfInertia(s)))).sum()
                 /cq.Shape.computeMass(s))**.5
        normalized = s.translate(-cq.Shape.centerOfMass(s)).scale(1/float(scale))
        info = dict(extents=d, axis_ratios=(np.array(d)/max(d)).tolist(),
                    fill=b['volume']/float(np.prod(d)), faces=b['faces'], volume=b['volume'])
        return info, normalized
    p, a = stats(pred)
    t, b = stats(truth)
    witness = zero_witness(pred,truth,cq,['scale'])['scale']
    observations = {}
    for z in [1,10,100]:
        try:
            left,right = (a,b) if z==1 else (a.scale(z),b.scale(z))
            common = left.intersect(right)
            vol = float(common.Volume())
            union = float(left.Volume()+right.Volume()-vol)
            observations[z] = dict(intersection=vol,iou=vol/union if union>0 else None,
                                  solids=len(common.Solids()),valid=bool(common.isValid()))
        except Exception as e:
            observations[z] = dict(exception=type(e).__name__)
    return dict(pred=p,truth=t,interior_witness=witness['status'],scale_intersections=observations)


def main(split):
    os.umask(0o077)
    sandbox = Path(__file__).resolve().parent/'diagnostic_geometry'
    sandbox.mkdir(exist_ok=True)
    worker = ROOT/'vllm_rft'
    source = (worker/'cad_worker_a6000.py').read_text()
    witness = (SIM/'diagnostics_1212/dimension_pilot_v1/zero_witness.py').read_text()
    helper = Path(__file__).read_text().split('def geometry_probe(',1)[1].split('def main(split):',1)[0]
    mark='report["metrics"] = compare_shapes(shape, truth, cq)'
    assert source.count(mark)==1
    source=source.replace('def main():', witness+'\n\ndef geometry_probe('+helper+'\ndef main():')
    source=source.replace(mark,'report["independent_probe"] = geometry_probe(shape, truth, cq)')
    (sandbox/'cad_worker_a6000.py').write_text(source)
    bridge=sandbox/'cad_worker_bridge.py'
    bridge.write_bytes((worker/bridge.name).read_bytes())
    launch=loadmod('diagnostic_bridge',bridge).sandbox_run
    def investigate(item):
        sid,kind,key,code,step=item
        path=OUT/(split+'_probe')/sid/(kind+'.json')
        if path.exists():
            assert read(path)['key']==key
            return
        r=launch(dict(code=code,truth_b64=base64.b64encode(step).decode()),timeout=600)
        assert r['valid_single'] and 'independent_probe' in r
        publish(path,dict(key=key,step_sha=sha(step),**r['independent_probe']))
    pairs=read(OUT/(split+'.json'))['changed_pairs']
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(investigate,records(pairs[:3],split)))


if __name__=='__main__':
    main(sys.argv[1])

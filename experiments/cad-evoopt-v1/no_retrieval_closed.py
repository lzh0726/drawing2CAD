"""Dev-only identifiability check: can the renderer see a completely enclosed cavity?"""
import base64
import importlib.util
import os
from pathlib import Path
import cv2
import numpy as np
from bench_manifest import RUN,MAN,lines,digest,read,write
from iter2_joint import pin

ROOT=RUN/'no_retrieval'
OUT=ROOT/'dev_closed_v1'
BOX=Path('geometry_sandbox').resolve()


def install():
    folder=OUT/'sandbox'
    p=folder/'cad_worker_bridge.py'
    write(p,(BOX/p.name).read_bytes(),immutable=True)
    src=BOX/'cad_worker_a6000.py'
    code=src.read_text()
    anchor='        shape, solid_count = extract_shape(imported, cq)\n        report = describe(shape)'
    assert code.count(anchor)==1
    code=code.replace(anchor,anchor+'''
        from render_8views import render_8views_png_bytes
        assert solid_count==1 and len(shape.Shells())>1
        solid=shape.Solids()[0]
        filled=cq.Solid.makeSolid(solid.outerShell())
        assert filled.isValid() and len(filled.Shells())==1
        report.update(number_shells=len(shape.Shells()),filled_vol=filled.Volume(),
            png=[[base64.b64encode(x).decode() for x in render_8views_png_bytes(obj)] for obj in [solid,filled]])
''')
    compile(code,src.name,'exec')
    write(folder/src.name,code.encode(),immutable=True)
    spec=importlib.util.spec_from_file_location('isolated_cavity_bridge',p)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    os.umask(0o077)
    bridge=install()
    v=ROOT/'dev_voxel_v1'
    assert read(v/'summary.json')['n']==60 and digest(v/'cases.json')==read(v/'summary.json')['pairs']
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={x['id']:x for x in lines(MAN/'bench_refs.jsonl') if x['split']=='dev'}
    assert len(refs)==60
    def decode(b):
        return cv2.imdecode(np.frombuffer(base64.b64decode(b),np.uint8),cv2.IMREAD_COLOR)
    rows=[]
    for i,r in sorted(refs.items()):
        old=read(v/'cases'/(i+'.json'))
        if old['vox']['truth_mesh']['shells']<=1:continue
        step=Path(r['step_path'])
        assert step.resolve()==Path('/data/lzh/rsi/readonly_eval/splits/dev_steps')/(i+'.step')
        assert digest(step)==r['step_sha256']==old['ref']
        result=bridge.sandbox_run(dict(step_b64=base64.b64encode(step.read_bytes()).decode()),timeout=145)
        assert result['valid_single'] and result['filled_vol']>=result['volume']
        a,b=[np.stack([decode(im) for im in ims]) for ims in result['png']]
        assert a.shape==b.shape==(8,256,256,3)
        diff=np.abs(a.astype(float)-b)
        rows.append(dict(id=i[:8],shells=result['number_shells'],void_ratio=1-result['volume']/result['filled_vol'],
             changed_pixels=int(np.any(diff>0,axis=-1).sum()),total_pixels=int(np.prod(a.shape[:3])),
             different_views=int(np.any(diff>0,axis=(1,2,3)).sum()),max_channel_change=float(diff.max())))
    pin(OUT/'summary.json',dict(dev=60,cases=rows,experiment='solid and filled outer shell re-rendered using identical cameras',
            script=digest(Path(__file__)),worker=digest(OUT/'sandbox/cad_worker_a6000.py')))


if __name__=='__main__':main()

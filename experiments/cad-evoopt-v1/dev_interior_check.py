from bench_manifest import RUN, SIM, MAN, read, lines, digest, publish
from pathlib import Path
import sys,base64,hashlib,os
from concurrent.futures import ThreadPoolExecutor
from bench_manifest import write
os.umask(0o077)
orig=Path('/data/lzh/vllm_rft')
worker=orig/'cad_worker_a6000.py'
bridge=orig/'cad_worker_bridge.py'
assert digest(worker)=='e01d4ba71fff9782e364c5ad81801a50ff45ec1df0d9e7e555335d6cb1a9fa8d'
assert digest(bridge)=='5ca653c714fa408e82fc18fa7fbb3f9a8b75df7a72bd4c296c810ac551617681'
sandbox=Path('interior_check').resolve()
probe="""
def shared_interior(pred,truth,cq):
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_State
    from OCP.gp import gp_Pnt
    import random
    solid_sets=[[BRepClass3d_SolidClassifier(s.wrapped) for s in body.Solids()] for body in (pred,truth)]
    assert all(solid_sets)
    boxes=[a.BoundingBox() for a in (pred,truth)]
    lo=[max(getattr(b,k+'min') for b in boxes) for k in 'xyz']
    hi=[min(getattr(b,k+'max') for b in boxes) for k in 'xyz']
    assert all(a>b for a,b in zip(hi,lo))
    eps=max(1e-5,min(a-b for a,b in zip(hi,lo))*1e-4)
    def inside(x):
        for solids in solid_sets:
            for classifier in solids:
                classifier.Perform(gp_Pnt(*x),1e-8)
                if classifier.State()==TopAbs_State.TopAbs_IN:
                    break
            else:
                return False
        return True
    rng=random.Random(42)
    hits=0
    for n in range(1,1025):
        x=[rng.uniform(a,b) for a,b in zip(lo,hi)]
        if inside(x) and all(inside([v+(offset if j==i else 0) for j,v in enumerate(x)]) for i in range(3) for offset in (-eps,eps)):
            hits+=1
            if hits==3: break
    return dict(shared_centres=hits,points_examined=n,delta=eps,probes_per_hit=7)
"""
s=worker.read_text()
statement='report["metrics"] = compare_shapes(shape, truth, cq)'
assert s.count(statement)==1 and s.count('def main():')==1
s=s.replace('def main():',probe+'\ndef main():').replace(statement,'report["interior"] = shared_interior(shape, truth, cq)')
write(sandbox/worker.name,s.encode(),True)
write(sandbox/bridge.name,bridge.read_bytes(),True)
sys.path.insert(0,str(sandbox))
import cad_worker_bridge
assert Path(cad_worker_bridge.__file__).resolve().parent==sandbox
d=RUN/'diagnostics'
src=d/'size_voxel_check/report.json'
q=read(src)
assert q['source_sha256']==digest(d/'verified_dimensions.json')
refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
def run(item):
 sid=item['id']; tag=item['method']
 assert sid in refs
 f=Path(refs[sid]['step_path'])
 assert f.resolve()==Path('/data/lzh/rsi/readonly_eval/splits/dev_steps')/(sid+'.step') and digest(f)==refs[sid]['step_sha256']==item['ref_sha256']
 if tag=='before':code=read(RUN/'bench/base/A'/sid/'winning.json')['winner']['code']
 else:code=read(d/('coordinate_control' if tag=='coordinate' else 'joint_confirm')/'selected'/(sid+'.json'))['code']
 assert hashlib.sha256(code.encode()).hexdigest()==item['code_sha256']
 result=cad_worker_bridge.sandbox_run(dict(code=code,truth_b64=base64.b64encode(f.read_bytes()).decode()),timeout=180)
 if 'interior' not in result:
  print('failed',sid[:8],tag,str(result.get('failure_kind','unknown'))[:30],flush=True)
  raise RuntimeError('Interior witness unavailable')
 data=dict(id=sid,method=tag,**result['interior'])
 print(sid[:8],tag,data['shared_centres'],data['points_examined'],flush=True)
 return data
targets=[x for x in q['cases'] if x['occt'][0]==0.]
assert len(targets)==3
with ThreadPoolExecutor(max_workers=3) as pool:
 witnesses=list(pool.map(run,targets))
publish(d/'size_voxel_check/interior.json',dict(source=digest(src),auxiliary_only=True,worker=digest(sandbox/worker.name),cases=witnesses))

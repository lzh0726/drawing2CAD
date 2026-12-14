from bench_manifest import RUN, SIM, MAN, read, lines, digest, publish
from pathlib import Path
import base64,hashlib,sys,os
from concurrent.futures import ThreadPoolExecutor
os.umask(0o077)
sandbox=Path('independent_geometry/sandbox').resolve()
assert digest(sandbox/'cad_worker_bridge.py')==digest(Path('/data/lzh/vllm_rft/cad_worker_bridge.py'))
assert 'report["voxel"] = voxel_measure(shape, truth, cq)' in (sandbox/'cad_worker_a6000.py').read_text()
sys.path.insert(0,str(sandbox))
import cad_worker_bridge as worker
assert Path(worker.__file__).resolve().parent==sandbox
d=RUN/'diagnostics'
src=d/'verified_dimensions.json'
assert digest(src)=='596aa3dadf9a6abbab8780869d3f6263312830f2cbb85dc96f7ce06c967c4f19'
q=read(src)['all_cases']
refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
keys=('iou_raw','iou_scale_aligned','iou_paper_normalized')
jobs=[]
for sid,c in q['coordinate'].items():
 options={'before':c['before'],'coordinate':c['after'],'joint':q['joint'][sid]['after']}
 if not any(min(x[k] for x in options.values())==0 and max(x[k] for x in options.values())>.1 for k in keys):continue
 assert sid in refs
 f=Path(refs[sid]['step_path'])
 assert f.resolve()==Path('/data/lzh/rsi/readonly_eval/splits/dev_steps')/(sid+'.step') and digest(f)==refs[sid]['step_sha256']
 for tag,stats in options.items():
  if tag=='before':code=read(RUN/'bench/base/A'/sid/'winning.json')['winner']['code']
  else:code=read(d/('coordinate_control' if tag=='coordinate' else 'joint_confirm')/'selected'/(sid+'.json'))['code']
  jobs.append((sid,tag,stats,code,f))
assert len(jobs)==6
out=d/'size_voxel_check'
def run(job):
 sid,tag,stats,code,f=job
 key=hashlib.sha256(code.encode()).hexdigest()
 receipt=out/sid/(tag+'.json')
 if not receipt.exists():
  raw=worker.sandbox_run(dict(code=code,truth_b64=base64.b64encode(f.read_bytes()).decode()),timeout=600)
  assert raw['valid_single'] and 'voxel' in raw
  v=raw['voxel']
  res={s:[k['poses']['raw']['iou'],k['poses']['scale']['iou'],k['norm']] for s,k in v['by_resolution'].items()}
  publish(receipt,dict(id=sid,method=tag,code_sha256=key,ref_sha256=digest(f),occt=[stats[k] for k in keys],voxel=res,
   open_edges=sum(v[k]['open_or_nonmanifold_edges'] for k in ('pred_mesh','truth_mesh'))))
 result=read(receipt)
 assert result['code_sha256']==key and result['ref_sha256']==digest(f)
 print('checked',sid[:8],tag,result['open_edges'],flush=True)
 return result
with ThreadPoolExecutor(max_workers=3) as pool:cases=list(pool.map(run,jobs))
publish(out/'report.json',dict(source_sha256=digest(src),scope='Dev-only auxiliary check of raw/scale/Norm zeros with >0.1 alternate in matched 39 cases. Frozen scores unchanged.',columns=keys,cases=cases,sandbox_sha256=digest(sandbox/'cad_worker_a6000.py')))

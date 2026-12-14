"""Post-selection check of all four changed Dev60 pairs, with an independent occupancy test."""
import base64,os,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from bench_manifest import RUN,MAN,lines,read,digest
from iter2_joint import sha,pin,NORM
from iter25_cut_screen import programs

sandbox=Path('independent_geometry/sandbox').resolve()
assert digest(sandbox/'cad_worker_bridge.py')==digest(Path('/data/lzh/vllm_rft/cad_worker_bridge.py'))
sys.path.insert(0,str(sandbox))
import cad_worker_bridge as worker
assert Path(worker.__file__).resolve().parent==sandbox
source=RUN/'iteration2/prism_dev'
out=source.parent/'prism_review'
assert digest(source/'report.json')=='e79f5472945ac716888f06b38ee6cc7dbe953bbf05146b3e9dc33a8c4f5ba43e'
r=read(source/'report.json')
assert digest(source/'paired.json')==r['pairs'] and digest(source/'sealed.json')==r['seal']
assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
pairs=read(source/'paired.json')
jobs=[]
for i,arm,code in programs()[0]:
    f=source/'blind'/(i+'.json')
    assert digest(f)==read(source/'sealed.json')['rows'][i]
    b=read(f)
    if b.get('selected'):
        assert b['before']['sha']==sha(code) and b['after']['sha']==sha(b['code'])
        jobs.extend([(i,'base',code),(i,'new',b['code'])])
assert len(jobs)==8


def score(job):
    i,k,code=job
    f=Path(refs[i]['step_path'])
    assert f.resolve()==Path('/data/lzh/rsi/readonly_eval/splits/dev_steps')/(i+'.step') and digest(f)==refs[i]['step_sha256']
    dest=out/i/(k+'.json')
    if not dest.exists():
        m=worker.sandbox_run(dict(code=code,truth_b64=base64.b64encode(f.read_bytes()).decode()),timeout=600)
        assert m['valid_single']
        v=m['voxel']
        ratio=v['pred_mesh']['occt_volume']/v['truth_mesh']['occt_volume']
        pin(dest,dict(ref=digest(f),code=sha(code),norm=pairs[i][k][NORM],voxel={x:t['norm'] for x,t in v['by_resolution'].items()},
                      pred_fill=float(m['volume']/np.prod(m['dimensions'])),volume_ratio=ratio,pred_dims=m['dimensions'],
                      open_edges=[v[q+'_mesh']['open_or_nonmanifold_edges'] for q in ['pred','truth']]))
    t=read(dest)
    assert t['ref']==digest(f) and t['code']==sha(code)
    return t


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(12)
    with ThreadPoolExecutor(2) as executor:result=list(executor.map(score,jobs))
    pin(out/'report.json',dict(status='completed',n=len(jobs)//2,source=digest(source/'report.json'),
        program=digest(Path(__file__)),worker=digest(sandbox/'cad_worker_a6000.py'),
        review={i[:8]:{k:r for (j,k,_),r in zip(jobs,result) if i==j} for i,_,_ in jobs}))

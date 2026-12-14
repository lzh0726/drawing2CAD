"""Check the suspicious pilot pair using only frozen trainer STEP descriptions."""
from bench_manifest import RUN, lines, digest, read
from iter5_voxel import POOL,pin
from score_stage import p1
import base64,numpy as np
I=RUN/'iteration2'
D=I/'voxel_train_check'
items=lines(POOL)
i,j=read(D/'protocol.json')['jobs'][7]
evidence=read(D/'scores'/f'{i}_{j}.json')
def one(k):
 r=items[k]
 step=Path(r['step_path'])
 assert r['reference_status']=='valid' and digest(step)==r['step_sha256']
 g=p1.bridge.sandbox_run(dict(step_b64=base64.b64encode(step.read_bytes()).decode()),timeout=130)
 return dict(v=g['volume'],bbox=g['dimensions'],center=g['center'],solids=g.get('solid_count'),id=k)
a=one(i)
b=one(j)
raw=float(evidence['iou_raw'])
bound=min(a['v'],b['v'])/max(a['v'],b['v'])
r=dict(pair_index=7,split='train pilot',official=evidence,truth=a,prediction=b,raw_upper=bound,
       raw_impossible=raw>bound+1.e-5,source=digest(D/'protocol.json'))
pin(I/'train_intersection_bound/report.json',r)

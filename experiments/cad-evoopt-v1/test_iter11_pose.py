"""Confirm 3D rotations and reindexed cameras with an asymmetric synthetic solid."""
import os,base64
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
from iter11_pose import OUT,transform,verify,inverse_view,projections,digest,pin
from iter2_rank import cp
from iter6_rgb import align

DEMO="""import cadquery as cq
result = cq.Workplane('XY').box(44,26,7)
result = result.union(cq.Workplane('XY').box(11,16,24).translate((-16,4,11)))
result = result.cut(cq.Workplane('XY').circle(4).extrude(40).translate((11,-6,-20)))
"""


def run():
    verify()
    bridge=cp.sandbox()
    def replay(k):
        code=transform(DEMO,k)
        r=bridge.sandbox_run(dict(exec_render=True,code=code,render_views=True,audit_projection=True,cand_timeout=90),timeout=130)
        assert r['ok'] and r['report']['valid_single']
        a=r['report']
        rendered=np.stack([cv2.imdecode(np.frombuffer(base64.b64decode(u),dtype='uint8'),cv2.IMREAD_COLOR) for u in r['pngs_b64']])
        views=align(rendered,np.array(a['boxes']),205/np.linalg.norm(a['dimensions']))
        images=inverse_view(views,projections(k),k)
        return float(a['volume']),np.stack([cv2.inRange(x,(0,0,0),(232,232,232))>0 for x in images])
    with ThreadPoolExecutor(max_workers=5) as pool:rows=list(pool.map(replay,range(24)))
    v,ref=rows[0]
    assert all(np.isclose(x,v,rtol=1.e-7) for x,y in rows)
    scores=np.array([np.sum(ref&m,(1,2))/np.sum(ref|m,(1,2)) for _,m in rows])
    report=dict(n=len(rows),views=int(scores.size),sil_min=float(scores.min()),sil_mean=float(scores.mean()),
        min_per_object=float(scores.mean(1).min()),volume_constant=True,passed=bool(scores.min()>.90 and scores.mean()>.97),
        script=digest(Path(__file__)),model=digest(Path('iter11_pose.py')))
    pin(OUT/'synthetic.json',report)
    assert report['passed']


if __name__=='__main__':
    os.umask(0o077)
    os.nice(12)
    run()

"""Counterfactual cavity experiment. Distinguish visibility from volume learning."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import base64
import hashlib
import os

import cv2
import numpy as np
from bench_manifest import RUN,digest,write,read
from iter2_joint import pin
from no_retrieval_data64 import image,occupancy,STEP
from no_retrieval_fit64 import predict
from no_retrieval_mass import overlap
import no_retrieval_mass as mass

OUT=RUN/'no_retrieval/cavity_controls_v1'
CACHE=Path('/data/lzh/cache/cad_evoopt_v1/no_retrieval/cavity_controls_v1')
GROUPS=('closed','occluded','shallow','width','through','open_side')


def specimen(tag,large,axis):
    s='import cadquery as cq\nblock=cq.Workplane("XY").box(82,62,36)\n'
    if tag=='closed':
        depth=20 if large else 6
        tool=f'cq.Workplane("XY").box(60,42,{depth})'
        void=60*42*depth
    elif tag=='open_side':
        # An edge slot with a visible bottom and side wall.
        depth=26 if large else 7
        tool=f'cq.Workplane("XY").box(37,27,{depth+2}).translate((25,0,{19-depth/2}))'
        void=34.5*27*depth
    else:
        depth,radius={'occluded':(28 if large else 16,9),'shallow':(12 if large else 4,20),
                      'width':(23,22 if large else 12),'through':(36 if large else 26,12)}[tag]
        tool=f'cq.Workplane("XY").workplane(offset={-19 if depth==36 else 18-depth}).circle({radius}).extrude({depth+3})'
        void=np.pi*radius**2*depth
    turn=['.rotate((0,0,0),(0,1,0),90)','.rotate((0,0,0),(1,0,0),-90)',''][axis]
    return s+f'cut={tool}\nresult=block.cut(cut){turn}\n',82*62*36-void


def render(worker,job):
    tag,axis,side=job
    code,volume=specimen(tag,side,axis)
    key=hashlib.sha256(code.encode()).hexdigest()[:24]
    r=worker.sandbox_run(dict(exec_render=True,code=code,render_views=True,lattice=True,audit_projection=True,
                             cand_timeout=90),timeout=145)
    assert r.get('ok') and len(r['pngs_b64'])==8,job
    m=r['report']
    assert m['valid_single'] and abs(m['volume']/volume-1)<1e-6,job
    paths=[]
    for j,blob in enumerate(r['pngs_b64']):
        f=CACHE/key/(key+'_'+str(j)+'.png')
        write(f,base64.b64decode(blob),immutable=True)
        paths.append(str(f))
    q=dict(id=key,images=paths)
    t=np.frombuffer(base64.b64decode(m['tri']),'<f4').reshape(-1,3,3).astype(float)
    t-=np.asarray(m['center'])
    b=np.asarray(m['boxes'])
    return q,t,b,volume


def main():
    os.umask(0o077)
    mass.OUT=OUT
    worker=mass.sandbox()
    jobs=[(name,k,flag) for name in GROUPS for k in range(3) for flag in [False,True]]
    with ThreadPoolExecutor(5) as ex:
        parts=list(ex.map(lambda j:render(worker,j),jobs))
    rows=[x[0] for x in parts]
    assert len(rows)==36 and len(set(r['id'] for r in rows))==36
    pin(OUT/'design.json',dict(n=36,script=digest(Path(__file__)),cases=[dict(group=j[0],axis=j[1],larger_void=j[2],
             inputs=[digest(Path(f)) for f in r['images']]) for j,r in zip(jobs,rows)],
             rules='6 changes x 3 axes, fixed envelope and opposite views, occupancy model sees anonymized views in correct camera order with randomized case order only. Paired material loss divided by true removed mass. No tuning or real benchmark.'))
    order=np.random.default_rng(42).permutation(len(rows))
    fields,w=predict([rows[j] for j in order])
    fields=fields[np.argsort(order)]
    pin(OUT/'predicted.json',dict(weights=w,design=digest(OUT/'design.json'),fields=[hashlib.sha256(x.tobytes()).hexdigest() for x in fields]))
    details=[]
    for j in range(0,len(parts),2):
        (a,x,bx,vx),(b,y,by,vy)=parts[j:j+2]
        assert np.allclose(bx,by,atol=1e-3) and vx>vy>0
        def pixels(r):return np.stack([cv2.imread(f) for f in r['images']])
        diff=np.any(pixels(a)!=pixels(b),axis=-1)
        camera_diff=float(np.abs(image(a)[0].astype(float)-image(b)[0]).mean())
        span=mass.cp.image_boxes(a['images'])[:,2:].max()
        scale=span/bx[:,2:].max()
        assert abs(span-mass.cp.image_boxes(b['images'])[:,2:].max())<=1
        t1,o=occupancy(x*scale,6)
        t2,u=occupancy(y*scale,6)
        assert max(o,u)<400 and all(abs(t.sum()/((scale/STEP)**3*v)-1)<.035 for t,v in ((t1,vx),(t2,vy)))
        z1,z2=fields[j:j+2]
        actual=(vx-vy)*(scale/STEP)**3
        changed=np.clip(t1-t2,0,1)
        support=(changed>.01)
        assert actual>0 and changed.sum()>0
        details.append(dict(group=jobs[j][0],axis=jobs[j][1],changed_views=int(diff.any((1,2)).sum()),
            changed_pixels=int(diff.sum()),camera_diff=camera_diff,true_fraction=(vx-vy)/vx,
            predicted_fraction=float((z1.sum()-z2.sum())/z1.sum()),mass_response=float((z1.sum()-z2.sum())/actual),
            local_response=float((z1-z2)[support].sum()/changed[support].sum()),
            outside=float(abs(z1-z2)[~support].sum()/actual),
            soft_before=overlap(t1,z1),soft_after=overlap(t2,z2)))
    agg={}
    for k in GROUPS:
        q=[r for r in details if r['group']==k]
        agg[k]=dict(n=len(q),pixel_identical=sum(r['changed_pixels']==0 for r in q),
                 **{t:float(np.mean([x[t] for x in q])) for t in q[0] if t not in ('group','axis')})
    pin(OUT/'summary.json',dict(aggregate=agg,details=details,seal=digest(OUT/'predicted.json')))


if __name__=='__main__':
    assert __debug__
    main()

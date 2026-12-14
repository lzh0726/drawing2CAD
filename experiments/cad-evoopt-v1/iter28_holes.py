"""Analytic, controlled through vs blind bore tests. No files from the real development or test sets."""
from pathlib import Path
import numpy as np
import cv2
from bench_manifest import RUN,digest
from iter2_joint import pin
from iter28_section import PALETTE,D,extract
from iter28_gate import verify,accept
from iter28_prism import build,_loops

OUT=RUN/'iteration2/prism_holes'
cv2.setNumThreads(1)


def render(axis,radius,open_side,h=14.):
    # At most one entering ray interval for a convex cylinder inside the box.
    dims=np.insert([72.,48.],axis,h)
    u,v=np.meshgrid(np.arange(256)-127.5,np.arange(256)-127.5)
    imgs=[]
    for j,d in enumerate(D):
        f=d/np.linalg.norm(d)
        right=np.cross([0,0,1],f)
        right/=np.linalg.norm(right)
        o=u[...,None]*right-v[...,None]*np.cross(f,right)
        a,b=(-dims-o)/f,(dims-o)/f
        near,far=np.minimum(a,b).max(2),np.maximum(a,b).min(2)
        on=far>=near
        front=o+far[...,None]*f
        back=o+near[...,None]*f
        plane=np.argmin(abs(abs(front)-dims),2)
        ink=np.sort(dims-abs(front),axis=2)[...,1]<.95
        paint=PALETTE[plane,j]
        if open_side==0 or d[axis]==open_side:
            def uv(x):return np.delete(x,axis,axis=2)-[22.,-9.]
            gap=np.linalg.norm(uv(front),axis=2)-radius
            cap=plane==axis
            hole=cap&(gap<0)
            ink|=cap&(abs(gap)<.8)
            # The half-depth pocket bottom has the same normal and color as the cap.
            paint=np.where(hole,110,paint)
            if open_side==0:
                end=np.linalg.norm(uv(back),axis=2)-radius
                on&=~(hole&(end<0))
            else:
                base=o-f*(o[:,:,axis]/f[axis])[...,None]
                end=np.linalg.norm(uv(base),axis=2)-radius
                paint=np.where(hole&(end<0),PALETTE[axis,j],paint)
            ink|=hole&(abs(end)<.8)
        imgs.append(np.where(on,np.where(ink,0,paint),255))
    return np.array(imgs,np.uint8)


def test():
    cases=[]
    for a in range(3):
        for radius in (5,10,18,26):
            for side in (0,1,-1):
                gray=render(a,radius,side)
                r=extract(gray)
                ok=bool(r and accept(verify(gray,r)) and build(r['mask'],r['axis'],r['half_px']))
                hole=ok and len(_loops(r['mask']>0))>1
                cases.append(dict(axis=a,radius=radius,side=side,accepted=ok,
                    bore=hole,correct_axis=bool(ok and r['axis']==a)))
    pin(OUT/'cases.json',cases)
    def group(through):
        rows=[t for t in cases if (t['side']==0)==through]
        return dict(n=len(rows),accepted=sum(t['accepted'] for t in rows),
            bore=sum(t['bore'] for t in rows),axis_and_bore=sum(t['correct_axis'] and t['bore'] for t in rows),
            solid_without_bore=sum(t['accepted'] and not t['bore'] for t in rows))
    pin(OUT/'report.json',dict(status='completed',n=len(cases),type='synthetic shape screen only',
        through=group(True),blind=group(False),seal=digest(OUT/'cases.json'),
        scripts={f:digest(Path(f)) for f in ['iter28_holes.py','iter28_gate.py','iter27_planes.py','iter28_prism.py','iter28_section.py']}))


if __name__=='__main__':test()

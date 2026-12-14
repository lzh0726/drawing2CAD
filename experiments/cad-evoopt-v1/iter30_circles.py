"""Use exact circle distances instead of testing a circle against its own 96 vertices."""
import cv2
import numpy as np
from iter28_prism import _loops,_profile,_separate


def clear(shapes):
    polygons=[p for p in shapes if p[1] is None]
    if polygons and not _separate(polygons):return False
    for i,(_,c) in enumerate(shapes):
        if c is None:continue
        x,y,r=map(float,c)
        for j,(v,b) in enumerate(shapes):
            if i==j:continue
            if b is not None:
                if j<i:continue
                d=np.hypot(x-b[0],y-b[1])
                gap=r-d-b[2] if i==0 else d-r-b[2]
            elif i==0:
                gap=r-np.max(np.hypot(v[:,0]-x,v[:,1]-y))
            else:
                # Inside the exterior, outside every other hole.
                d=cv2.pointPolygonTest(v.astype('float32'),(x,y),True)
                gap=(d if j==0 else -d)-r
            if gap<.5:return False
    return True


def build(mask,axis,half_px,scale=1.,center=(0.,0.,0.)):
    """Return sandbox-compatible CadQuery code, or None for ambiguous topology."""
    mask=np.asarray(mask)
    if (mask.shape!=(385,385) or axis not in (0,1,2) or not np.isin(mask,[0,1,255]).all()
            or mask[[0,-1]].any() or mask[:,[0,-1]].any()):return None
    if len(center)!=3 or not np.isfinite([half_px,scale,*center]).all() or min(half_px,scale)<=0:return None
    loops=_loops(mask!=0)
    if sum(area>0 for area,_ in loops)!=1:return None
    shapes=[_profile(area,v) for area,v in loops]
    if any(not 3<=len(v)<=128 for v,_ in shapes) or not clear(shapes):return None
    z=float(half_px*scale)
    origin=list(map(float,center))
    origin[axis]+=z if axis==1 else -z
    plane=('YZ','XZ','XY')[axis]
    sketch=f"cq.Workplane('{plane}', origin={tuple(origin)})"
    for vertices,circle in shapes:
        if circle:
            x,y,r=(float(s*scale) for s in circle)
            sketch+=f'.moveTo({x},{y}).circle({r})'
        else:
            pairs=list(map(tuple,(vertices*scale).tolist()))
            sketch+=f'.polyline({pairs}).close()'
    code=f'import cadquery as cq\nresult = {sketch}.extrude({2*z})\n'
    return code if len(code)<64000 else None

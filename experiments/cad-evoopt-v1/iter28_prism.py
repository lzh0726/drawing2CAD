"""Extrude a single material section with holes. Image rows point along the second world axis."""
import numpy as np


def _loops(mask):
    # Follow pixel boundaries, not pixel centres. Outer rings have positive signed area.
    edges={}
    for dx,dy in ((0,-1),(1,0),(0,1),(-1,0)):
        y,x=np.where(mask & ~np.roll(mask,(-dy,-dx),axis=(0,1)))
        for a,b in zip(x.tolist(),y.tolist()):
            p=(a+(1+dx+dy)//2,b+(1+dy-dx)//2)
            if p in edges:return []  # diagonal point contact
            edges[p]=(p[0]-dy,p[1]+dx)
    rings=[]
    while edges:
        start=next(iter(edges))
        path=[start]
        while (p:=edges.pop(path[-1]))!=start:path.append(p)
        v=np.asarray(path,float)-mask.shape[0]/2
        area=np.sum(v[:,0]*np.roll(v[:,1],-1)-v[:,1]*np.roll(v[:,0],-1))/2
        if abs(area)<9 or len(rings)>=33:return []
        rings.append((area,v))
    return sorted(rings,key=lambda r:-r[0])


def _polygon(v,limit):
    # Split the closed ring at opposite vertices.
    v=np.vstack((v,v[0]))
    far=int(np.argmax(np.linalg.norm(v-v[0],axis=1)))
    stack=[(far,len(v)-1),(0,far)]
    keep=[]
    while stack:
        a,b=stack.pop()
        d=v[b]-v[a]
        q=v[a:b]-v[a]
        t=np.clip((q@d)/(d@d),0,1)
        dist=np.linalg.norm(q-t[:,None]*d,axis=1)
        k=int(np.argmax(dist))
        if dist[k]>limit:stack.extend([(a+k,b),(a,a+k)])
        else:keep.append(a)
    return v[keep]


def _profile(area,v):
    # Fit the centres of the boundary edges and use the measured area to set the radius.
    m=(v+np.roll(v,1,axis=0))/2
    center=np.linalg.lstsq(np.column_stack((2*m,np.ones(len(m)))),np.sum(m*m,axis=1),rcond=None)[0][:2]
    r=np.sqrt(abs(area)/np.pi)
    err=np.abs(np.linalg.norm(m-center,axis=1)-r)
    if r>=3.5 and err.max()<.8 and np.mean(err**2)<.15:
        t=np.arange(96)*2*np.pi/96
        return center+r*np.column_stack((np.cos(t),np.sin(t))),(*center,r)
    # A one-pixel staircase on a straight rim should not become hundreds of CAD edges.
    for limit in (1.2,.8):
        poly=_polygon(v,limit)
        x,y=poly.T
        approx=.5*(x@np.roll(y,-1)-y@np.roll(x,-1))
        if abs(approx/area-1)<=.02:return poly,None
    return v,None


def _separate(profiles):
    # Reject crossings and near contact after simplification, including across rings.
    points=np.vstack([v for v,_ in profiles])
    ends=np.cumsum([len(v) for v,_ in profiles])
    nxt=np.arange(1,len(points)+1)
    nxt[ends-1]=np.r_[0,ends[:-1]]
    d=points[nxt]-points
    def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
    for i,p in enumerate(points):
        j=np.arange(len(points))
        j=j[(j!=i)&(j!=nxt[i])&(nxt[j]!=i)]
        q=points[j]-p
        t=np.clip(q@d[i]/(d[i]@d[i]),0,1)
        if np.any(np.sum((q-t[:,None]*d[i])**2,axis=1)<.25):return False
        if np.any((cross(d[i],q)*cross(d[i],q+d[j])<0)&
                  (cross(d[j],-q)*cross(d[j],d[i]-q)<0)):return False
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
    if any(not 3<=len(v)<=128 for v,_ in shapes) or not _separate(shapes):return None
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

"""Fit one or two adjacent prismatic layers to an XYZ occupancy field."""
import numpy as np
from iter28_prism import _loops, _polygon, _separate


def _wires(field, level):
    # Rows are the second in-plane coordinate. _loops follows cell boundaries,
    # with the material to the left, including clockwise interior contours.
    f = np.pad(field.T, 1)
    mask = f >= level
    # Drop isolated positive speckles only. Never close narrow gaps or fill bores.
    adjacent = np.logical_or.reduce([np.roll(mask,d,a) for d in (-1,1) for a in (0,1)])
    if (mask & ~adjacent).sum()>.02*mask.sum():
        return None
    f[~adjacent & mask] = 0.
    mask &= adjacent
    loops = _loops(mask)
    if not loops:
        # _loops rejects small rings (<9 cells). Keep small bores if possible.
        dense = _loops(mask.repeat(3,0).repeat(3,1))
        loops = [(area/9,v[::3]/3) for area,v in dense]
    if sum(a>0 for a,_ in loops)!=1:
        return None
    wires = []
    polygons = []
    for area,v in loops:
        side = np.roll(v,-1,0)-v
        normal = np.column_stack((-side[:,1],side[:,0]))
        mid = v+side*.5
        def sample(q):
            x,y = np.floor(q+len(f)*.5).astype(int).T
            return f[y,x]
        inside,outside = sample(mid+.5*normal),sample(mid-.5*normal)
        shift = (level-outside)/np.maximum(inside-outside,1e-8)-.5
        offset = np.clip(shift,-.45,.45)[:,None]*normal
        # At corners interpolate both coordinates, on straight edges take the mean.
        corners = v+(offset+np.roll(offset,1,0))/np.maximum(1,abs(normal)+abs(np.roll(normal,1,0)))
        samples = mid+offset
        a,b,c = np.linalg.lstsq(np.column_stack((2*samples,np.ones(len(v)))),
                                (samples**2).sum(1),rcond=None)[0]
        radius = np.sqrt(max(0.,c+a*a+b*b))
        err = abs(np.linalg.norm(samples-[a,b],axis=1)-radius)
        rectangular = abs(area)==np.prod(np.ptp(v,axis=0))
        if not rectangular and radius >= 2 and err.max()<.65 and np.mean(err**2)<.10:
            wires.append(('circle',np.array([a,b,radius])))
            continue
        poly = _polygon(corners,.48)
        if not 3<=len(poly)<=100:
            return None
        polygons.append((poly,None))
        wires.append(('polygon',poly))
    if polygons and not _separate(polygons):
        return None
    return wires


def _solid(wires,axis,low,high,step):
    origin = [0.,0.,0.]
    # CadQuery's XZ sketch has normal -Y.
    origin[axis] = float(step*(high if axis==1 else low))
    plane = ('YZ','XZ','XY')[axis]
    expr = f"cq.Workplane('{plane}', origin={tuple(origin)})"
    for kind,values in wires:
        coords = (values*step).tolist()
        if kind=='circle':
            x,y,r = coords
            expr += f'.moveTo({x},{y}).circle({r})'
        else:
            expr += f'.polyline({list(map(tuple,coords))}).close()'
    return expr+f'.extrude({float((high-low)*step)})'


def _crossing(volume,k,rays,level):
    """Median subvoxel displacement of a face from grid boundary k."""
    left = volume[k-1][rays] if k else np.zeros(rays.sum())
    right = volume[k][rays] if k<len(volume) else np.zeros(rays.sum())
    usable = (left>=level)!=(right>=level)
    if not usable.any():
        return 0.
    return float(np.median((level-left[usable])/(right[usable]-left[usable]))-.5)


def _fit(volume,axis,step,level):
    n = len(volume)
    solid = volume>=level
    mass = solid.sum((1,2))
    active = np.flatnonzero(mass>=max(2,.05*mass.max()))
    if not len(active):
        return []
    lo,hi = int(active[0]),int(active[-1]+1)
    if not mass[lo:hi].all():
        return []
    sums = np.concatenate([np.zeros_like(volume[:1]),volume.cumsum(0)])
    counts = np.concatenate([np.zeros_like(solid[:1]),solid.cumsum(0)])
    def profile(a,b):
        return (sums[b]-sums[a])/(b-a)
    def fit(cuts):
        hit,extra = 0,0
        masks = []
        for a,b in zip(cuts,cuts[1:]):
            m = profile(a,b)>=level
            if m.sum()<3 or (masks and not (m&masks[0]).any()):
                return 0.
            masks.append(m)
            overlap = (counts[b]-counts[a])[m].sum()
            hit += overlap
            extra += m.sum()*(b-a)-overlap
        return float(hit/(mass.sum()+extra))
    single = (lo,hi)
    scores = [(fit(single),single)]
    if hi-lo>1:
        score,split = max((fit((lo,k,hi)),k) for k in range(lo+1,hi))
        if score>scores[0][0]+.015:
            scores.append((score,(lo,split,hi)))
    candidates = []
    for score,cuts in scores:
        if score<.65:
            continue
        fields = [profile(a,b) for a,b in zip(cuts,cuts[1:])]
        contours = [_wires(f,level) for f in fields]
        if not all(contours):
            continue
        empty = np.zeros_like(solid[0])
        masks = [empty]+[f>=level for f in fields]+[empty]
        z = [k-n/2+_crossing(volume,k,masks[j]^masks[j+1],level) for j,k in enumerate(cuts)]
        if min(np.diff(z))<.15:
            continue
        parts = [_solid(w,axis,z[j],z[j+1],step) for j,w in enumerate(contours)]
        expr = parts[0] if len(parts)==1 else parts[0]+'.union('+parts[1]+')'
        code = 'import cadquery as cq\nresult = '+expr+'\n'
        if len(code)<64000:
            candidates.append(dict(code=code,score=score,axis=axis))
    return candidates


def propose(g,step):
    """Return at most three hypotheses. Score is voxel IoU before wire simplification."""
    g = np.asarray(g,float)
    if g.shape not in ((32,)*3,(64,)*3) or not np.isfinite(g).all() or not np.isfinite(step) or step<=0:
        raise ValueError('Expected a finite 32³ or 64³ field and a positive cell size')
    if g.max()<.2:
        return []
    level = min(.5,.55*float(g.max()))
    candidates = [p for axis in range(3) for p in _fit(np.moveaxis(g,axis,0),axis,step,level)]
    return sorted(candidates,key=lambda p:(-p['score'],len(p['code'])))[:3]


if __name__=='__main__':
    # Synthetic two-cell plate with an off-center circular bore, then a boss.
    g = np.zeros((32,)*3)
    assert not propose(g,2.)
    g[4:27,8:25,11:13] = 1
    x,y = np.indices((32,32))
    g[(x-15.5)**2+(y-16.5)**2<16] = 0
    for axis,plane in enumerate(('YZ','XZ','XY')):
        p = propose(np.moveaxis(g,2,axis),2.)[0]
        origin = [0.,0.,0.]
        origin[axis] = -6. if axis==1 else -10.
        assert p['axis']==axis and p['score']==1. and f"'{plane}', origin={tuple(origin)}" in p['code']
        assert '.circle(' in p['code'] and '.extrude(4.0)' in p['code']
    g[4:27,8:25,11:13] = 1
    g[9:22,10:21,13:19] = 1
    code = propose(g,.5)[0]['code']
    assert '.extrude(1.0).union(' in code and code.strip().endswith('.extrude(3.0))')

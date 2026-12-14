"""Recover thin plates from fractional voxel mass, without a per-voxel 0.5 cut."""
import numpy as np
from no_retrieval_extrude import _solid, _wires


def _interval(profile):
    # A ray through the interior of a plate has integral equal to its thickness.
    # At any cell wall inside it the cumulative mass is the distance to its start.
    width = profile.sum()
    n = len(profile)
    z = np.arange(n)-n/2
    centroid = profile@(z+.5)/width
    mass = profile.cumsum()
    centers = np.r_[centroid,z+1-mass+width/2]
    centers = np.clip(centers,(width-n)/2,(n-width)/2)
    low = centers[:,None]-width/2
    bins = np.maximum(0,np.minimum(z+1,low+width)-np.maximum(z,low))
    error = ((bins-profile)**2).sum(1)
    # A sub-cell plate wholly in one cell has no observable sub-cell offset.
    i = np.argmin(error+1e-10*abs(centers-centroid))
    return float(low[i,0]),float(low[i,0]+width),bins[i]


def _islands(field,level):
    """Keep one connected sheet. Reject substantial detached material."""
    mask = field>=level
    if mask.sum()<16:
        return None
    keep = np.zeros_like(mask)
    p = np.pad(mask,1)
    neighbors = sum(p[y:y+len(mask),x:x+len(mask)].astype(int)
                    for x,y in ((0,1),(2,1),(1,0),(1,2)))
    seed = ((neighbors+field)*mask).argmax()
    keep[np.unravel_index(seed,field.shape)] = True
    while True:
        p = np.pad(keep,1)
        more = mask & (p[:-2,1:-1]|p[2:,1:-1]|p[1:-1,:-2]|p[1:-1,2:])
        if not (more & ~keep).any():
            break
        keep |= more
    if keep.sum()<.97*mask.sum():
        return None
    # Don't close any gaps: a one-cell negative stripe may be a slot.
    return keep


def _axis(v,axis,step):
    n = len(v)
    mass = v.sum((1,2))
    i = int(np.argmax(np.convolve(mass,np.ones(6),'valid')))
    if mass[i:i+6].sum()<.83*mass.sum():
        return []
    slab = v[i:i+6]
    depth = slab.sum(0)
    # The upper plateau gives full-depth rays even when the profile has holes.
    peak = float(np.partition(depth.ravel(),-12)[-12])
    if peak<.20 or peak>3.6:
        return []
    core = depth>=.72*peak
    profile = np.zeros(n)
    profile[i:i+6] = np.median(slab[:,core],axis=1)
    width = profile.sum()
    if not .22<=width<=3.35 or profile.max()<.09:
        return []
    low,high,bins = _interval(profile)
    # Through rays should share one axial distribution, even where the
    # footprint is partly occupied. Reject tilted, offset or stacked sheets.
    discrepancy = abs(slab-profile[i:i+6,None,None]*(depth/width)).sum()
    if discrepancy>.50*depth.sum():
        return []
    field = np.minimum(depth/width,1.)
    candidates = []
    previous = None
    for level in (.5,.36):
        mask = _islands(field,level)
        if mask is None or (previous is not None and (mask^previous).sum()<max(3,.01*mask.sum())):
            continue
        # Fractional overlap before vectorizing. Count off-slab material too.
        hit = np.minimum(slab[:,mask],bins[i:i+6,None]).sum()
        score = min(1.,float(hit/(mass.sum()+width*mask.sum()-hit)))
        if score<.48:
            continue
        section = field.copy()
        section[(field>=level)&~mask] = 0.
        wires = _wires(section,level)
        if not wires:
            continue
        code = 'import cadquery as cq\nresult = '+_solid(wires,axis,low,high,step)+'\n'
        if len(code)<64000:
            candidates.append(dict(code=code,axis=axis,score=score))
            previous = mask
    return candidates


def propose(g,step):
    """XYZ fractional occupancy; score is soft grid overlap, not measured CAD IoU."""
    g = np.asarray(g,float)
    if g.shape not in ((32,)*3,(64,)*3) or not np.isfinite(g).all() or not np.isfinite(step) or step<=0:
        raise ValueError('Expected a finite 32³ or 64³ field and a positive cell size')
    # Estimate the empty-space response before integrating a long ray.
    floor,upper = np.quantile(g,[.5,.8])
    if floor>=.10:
        return []
    v = np.clip((g-floor)/(1-floor),0.,1.)
    # Small positive noise integrated over 64 cells can exceed a thin wall.
    v[v<np.clip(4*(upper-floor),.001,.04)] = 0.
    if v.max()<.09:
        return []
    candidates = [p for axis in range(3) for p in _axis(np.moveaxis(v,axis,0),axis,step)]
    return sorted(candidates,key=lambda p:-p['score'])[:2]


if __name__=='__main__':
    import ast
    x,y = np.indices((64,64))+.5-32
    z = np.arange(64)-32
    plate = (abs(x)<23)&(abs(y)<17)&((x-5)**2+(y+3)**2>6**2)
    plate &= ~((x<-9)&(abs(y-5)<2))
    for low,high in ((-.15,.15),(.2,.6),(-2.3,-.6),(4.5,7.5)):
        heights = np.maximum(0,np.minimum(z+1,high)-np.maximum(z,low))
        g = .002+.998*plate[:,:,None]*heights
        for axis,plane in enumerate(('YZ','XZ','XY')):
            item = propose(np.moveaxis(g,2,axis),2.)[0]
            assert item['axis']==axis and item['score']>.999
            code = item['code']
            expr = ast.parse(code).body[-1].value
            assert np.isclose(ast.literal_eval(expr.args[0]),2*(high-low))
            base = next(c for c in ast.walk(expr) if isinstance(c,ast.Call) and c.keywords)
            origin = ast.literal_eval(base.keywords[0].value)
            assert ast.literal_eval(base.args[0])==plane and '.circle(' in code
            poly = next(c for c in ast.walk(expr) if isinstance(c,ast.Call) and c.func.attr=='polyline')
            assert len(ast.literal_eval(poly.args[0]))==8  # rectangular notch retained
            if np.count_nonzero(heights)>1:
                assert np.isclose(origin[axis],2*(high if axis==1 else low))
    assert propose(np.zeros_like(g),1.)==[]
    assert not propose(g+np.roll(g,12,axis=2),1.)
    ring = ((x*x+y*y>=100)&(x*x+y*y<144))[:,:,None]
    noisy = .15*ring*((z==-1)|(z==0))+np.random.default_rng(42).normal(0,.002,g.shape)
    assert propose(noisy.clip(0,1),1.)[0]['code'].count('.circle(')==2

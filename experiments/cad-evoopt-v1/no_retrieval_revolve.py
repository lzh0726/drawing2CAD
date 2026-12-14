"""Fit closed axial sections to a soft XYZ occupancy grid, in grid-centred units."""
import numpy as np
from iter28_prism import _loops, _polygon, _separate


def _component(mask):
    """Keep one edge-connected section. A diagonal join is not a solid."""
    left = np.pad(mask, 1)
    best = []
    for y, x in zip(*np.where(left)):
        if not left[y,x]:
            continue
        part = [(y,x)]
        left[y,x] = False
        for a,b in part:
            for i,j in ((a-1,b),(a+1,b),(a,b-1),(a,b+1)):
                if left[i,j]:
                    left[i,j] = False
                    part.append((i,j))
        if len(part)>len(best):
            best = part
    out = np.zeros_like(left)
    if best:
        out[tuple(zip(*best))] = True
    return out[1:-1,1:-1]


def _radial(grid, origin):
    n = len(grid)
    u = np.arange(n)+.5-n/2
    radius = np.hypot(u[:,None]-origin[0],u[None,:]-origin[1])
    # Half-voxel annuli preserve narrow walls spanning two integer shells.
    idx = np.floor(radius*2).astype(int).ravel()
    count = np.bincount(idx)
    bins = np.flatnonzero(count)
    rings = np.arange(len(count))
    profile = np.array([np.interp(rings,bins,np.bincount(idx,row.ravel())[bins]/count[bins])
                        for row in grid])
    return profile,idx


def _contours(mask):
    # Work at 2x in both dimensions. Pixel boundaries, including the axis,
    # are exactly half a voxel away from the original axial sample centres.
    m = np.repeat(mask,2,axis=0)
    loops = _loops(np.pad(m,1))
    if sum(area>0 for area,_ in loops)!=1:
        return []
    for tol in (1.3,.75,.01):
        paths = []
        for area,v in loops:
            w = _polygon(v,tol)
            x,y = w.T
            new_area = (x@np.roll(y,-1)-y@np.roll(x,-1))/2
            if len(w)<3 or len(w)>100 or abs(new_area/area-1)>.035:
                break
            paths.append((w+[m.shape[0]/2,0])*.5)
        if len(paths)==len(loops) and _separate([(p,None) for p in paths]):
            return paths
    return []


def _program(paths,axis,origin,step):
    plane = ('XY','XY','XZ')[axis]
    end = (1,0) if axis==0 else (0,1)
    base = tuple((origin*step).round(8).tolist())
    code = f"import cadquery as cq\nresult = cq.Workplane('{plane}', origin={base})"
    for p in paths:
        points = (p[:,::-1] if axis==0 else p)*step
        code += f".polyline({list(map(tuple,points.round(8).tolist()))}).close()"
    return code + f".revolve(360, (0,0), {end})\n"


def propose(g,step):
    """Return at most two solids. Score measures grid agreement, not reference IoU."""
    g = np.asarray(g,dtype=float)
    if g.shape not in ((32,)*3,(64,)*3) or not np.isfinite(g).all() or not 0<step<np.inf:
        return []
    if g.min()<0 or g.max()>1 or g.max()<.3:
        return []
    n = len(g)
    level = min(.5,.7*g.max())
    hard = g>=level
    # Ignore isolated threshold crossings for centring and ranking only.
    # Keep unmodified probabilities for measuring the section itself.
    padded = np.pad(hard.astype(np.uint8),1)
    neighbors = sum(np.roll(padded,k,axis=a) for a in range(3) for k in (-1,1))
    hard &= neighbors[1:-1,1:-1,1:-1]>=2
    if hard.sum()<20:
        return []
    # Opposite extents estimate the lateral axis. Ignore isolated outliers.
    center = []
    for axis in range(3):
        mass = np.moveaxis(hard,axis,0).sum((1,2))
        support = np.flatnonzero(mass>=max(1,.06*mass.max()))
        center.append((support[0]+support[-1]+1-n)/2)
    options = []
    for axis in range(3):
        origin = np.array(center)
        origin[axis] = 0
        grid = np.moveaxis(g,axis,0)
        label = np.moveaxis(hard,axis,0)
        profile,idx = _radial(grid,np.delete(origin,axis))
        for threshold in (level,level*.76):
            mask = _component(profile>=threshold)
            if mask.sum()<8:
                continue
            filled = mask[:,idx].reshape(grid.shape)
            overlap = (filled&label).sum()/(filled|label).sum()
            if overlap<.72:
                continue
            # Penalize angular disagreement, downweight uncertain voxels.
            loss = (abs(grid-level)*(label!=filled)).sum()
            agreement = 1-loss/(abs(grid-level)*(label|filled)).sum().clip(min=1e-9)
            score = float(.5*(overlap+agreement))
            if score>=.89:
                options.append((score,mask,axis,origin))
    result = []
    for score,mask,axis,origin in sorted(options,key=lambda r:-r[0]):
        paths = _contours(mask)
        if not paths:
            continue
        code = _program(paths,axis,origin,step)
        if all(r['code']!=code for r in result):
            result.append(dict(code=code,score=score,axis=axis))
        if len(result)==2:
            break
    return result


if __name__=='__main__':
    import ast
    for n in (32,64):
        x,y,z = np.indices((n,)*3)+.5-n/2
        for axis in range(3):
            h,a,b = np.roll(np.array([x,y,z]),-axis,axis=0)
            radius = np.hypot(a,b)
            for bore in (0,6,9):
                g = (radius<10)&(radius>=bore)&(h>=-7)&(h<9)
                out = propose(.1+.8*g,2.)
                assert out[0]['axis']==axis and out[0]['score']>.99
                code = out[0]['code']
                compile(code,'<generated>','exec')
                poly = ast.literal_eval(code.split('.polyline(')[1].split(').close')[0])
                if axis==0:
                    poly = [(r,t) for t,r in poly]
                assert set(poly)=={(r,t) for r in (bore*2.,20.) for t in (-14.,18.)}
    assert not propose((abs(x)<10)&(abs(y)<10)&(abs(z)<8),1)
    print('18 solid, bored and thin-wall cases plus a rectangular control passed')

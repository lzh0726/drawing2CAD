"""Fit continuous surfaces of revolution to a single XYZ probability field."""
import numpy as np
from no_retrieval_revolve import _component, _contours, _program, _radial
from iter28_prism import _separate


def _crossings(grid,radius,level):
    """Interpolate oriented isocontour samples at actual mean shell radii."""
    n = len(grid)
    idx = np.floor(radius.ravel()*4).astype(int)
    count = np.bincount(idx)
    keep = count>0
    r = np.bincount(idx,radius.ravel())[keep]/count[keep]
    f = np.array([np.bincount(idx,v.ravel())[keep]/count[keep] for v in grid])
    z = np.arange(n)+.5-n/2
    def samples(values,u,v,axial=False):
        i,j = np.where((values[:,1:]>=level)!=(values[:,:-1]>=level))
        left,right = values[i,j],values[i,j+1]
        diff = right-left
        cross = u[j]+(u[j+1]-u[j])*(level-left)/diff
        if axial and level==.5:
            # For one partially occupied cell next to a saturated neighbour
            # integrate the fraction, avoiding bias toward integer elevations.
            sharp = ((np.minimum(left,right)<.01)|(np.maximum(left,right)>.99)) & (abs(diff)>.5)
            cross[sharp] = (u[j]+.5+np.sign(diff)*(1-left-right))[sharp]
        return cross,v[i],np.sign(diff)
    vertical = samples(f,r,z)
    # A sub-cell wall only partially covers each ray even away from its ends.
    # Estimate the occupied plateau for that ray before locating the end faces.
    plateau = np.partition(f,-3,axis=0)[-3]
    axial = f/np.where(plateau>.45,plateau,1)
    horizontal = samples(np.pad(np.minimum(axial.T,1.),((0,0),(1,1))),np.r_[z[0]-1,z,z[-1]+1],r,True)
    return vertical,horizontal


def _line(a,b,crossings):
    # Fit the measured boundary, retaining the grid contour's choice of side.
    d = b-a
    j = int(np.argmax(abs(d)))
    k = 1-j
    slope = d[k]/d[j]
    offset = a[k]-slope*a[j]
    if k==0 and a[0]==b[0]==0:
        return np.array([1.,0.]),0.
    x,y,sign = crossings[k]
    lo,hi = sorted((a[j],b[j]))
    pad = min(.2,.1*(hi-lo))
    selected = ((sign==np.sign(d[j])*(1-2*j)) &
                (y>=lo+pad)&(y<=hi-pad)&(abs(x-y*slope-offset)<1.1))
    x,y = x[selected],y[selected]
    if len(x):
        # Estimate taper from long supported slopes. Do not turn noise on
        # cylindrical faces into a cone or round away the intervening steps.
        if abs(slope)>.04 and len(x)>=5 and np.ptp(y)>3:
            m = np.polyfit(y,x,1)[0]
            if abs(m-slope)*(hi-lo)<1.6:
                slope = m
        offset = float(np.median(x-y*slope))
    normal = np.zeros(2)
    normal[k],normal[j] = 1.,-slope
    return normal,offset


def _refine(paths,crossings):
    refined = []
    for p in paths:
        lines = [_line(a,b,crossings) for a,b in zip(p,np.roll(p,-1,axis=0))]
        vertices = []
        for i,(u,h) in enumerate(lines):
            v,t = lines[i-1]
            if abs(u[0]*v[1]-u[1]*v[0])<.08:
                return []
            vertices.append(np.linalg.solve([u,v],[h,t]))
        q = np.array(vertices)
        if q[:,0].min() < -1e-7 or abs(q-p).max()>1.3:
            return []
        q[:,0] = np.maximum(q[:,0],0)
        edges = np.roll(q,-1,0)-q
        if np.any((edges*(np.roll(p,-1,0)-p)).sum(1)<=0):
            return []
        refined.append(q)
    # Retain walls thinner than a voxel but reject crossing or touching loops.
    if not _separate([(p*2,None) for p in refined]):
        return []
    return refined


def _fit_score(paths,radius,grid,level):
    # Scan the actual continuous sketch at each voxel centre, not the binned mask.
    inside = np.zeros(grid.shape,bool)
    z = np.arange(len(grid))+.5-len(grid)/2
    for p in paths:
        for (r,h),(s,k) in zip(p,np.roll(p,-1,0)):
            rows = (z>h)!=(z>k)
            if rows.any():
                boundary = r+(s-r)*(z[rows]-h)/(k-h)
                inside[rows] ^= radius<boundary[:,None,None]
    target = grid>=level
    union = inside|target
    if not union.any():
        return 0.
    err = abs(grid-level)
    agreement = 1-err[inside^target].sum()/max(1e-9,err[union].sum())
    return float(.5*((inside&target).sum()/union.sum()+agreement))


def propose(g,step):
    """Return at most two supported CadQuery solids. Score is grid agreement."""
    g = np.asarray(g,dtype=float)
    if g.shape not in ((32,)*3,(64,)*3) or not np.isfinite(g).all() or not 0<step<np.inf:
        return []
    if g.min()<0 or g.max()>1 or g.max()<.35:
        return []
    level = min(.5,.8*g.max())
    n = len(g)
    u = np.arange(n)+.5-n/2
    weights = np.maximum(g-.45*level,0)
    center = np.array([u@np.moveaxis(weights,i,0).sum((1,2)) for i in range(3)])/weights.sum()
    center[abs(center)<.06] = 0.
    options = []
    for axis in range(3):
        grid = np.moveaxis(g,axis,0)
        origin = center.copy()
        origin[axis] = 0.
        xy = np.delete(origin,axis)
        radius = np.hypot(u[:,None]-xy[0],u[None,:]-xy[1])
        profile,idx = _radial(grid,xy)
        mask = _component(profile>=level)
        if mask.sum()<8:
            continue
        # Fractional end cells depress both radial rims of a thin wall. Avoid
        # interpreting a single half-bin recess at a cap as an extra shoulder.
        rows = np.flatnonzero(mask.any(1))
        if len(rows)>3:
            for i,d in ((rows[0],1),(rows[-1],-1)):
                rim = mask[i+d]
                missing = rim & ~mask[i]
                if (np.array_equal(rim,mask[i+2*d]) and missing.sum()==1
                        and not (mask[i]&~rim).any() and profile[i,missing][0]>.65*level):
                    mask[i] = rim
        rough = mask[:,idx].reshape(grid.shape)
        target = grid>=level
        if (rough&target).sum()<.45*(rough|target).sum():
            continue
        paths = _contours(mask)
        if not paths:
            continue
        # A stricter second isosurface probes overfilled walls; never bypass
        # the original probability field to select or score that hypothesis.
        for threshold in (level,min(.94*g.max(),level+.095)):
            refined = _refine(paths,_crossings(grid,radius,threshold))
            if not refined:
                continue
            score = _fit_score(refined,radius,grid,level)
            if score>=.88:
                code = _program(refined,axis,origin,step)
                if not any(p['code']==code for p in options):
                    options.append(dict(code=code,axis=axis,score=score))
    return sorted(options,key=lambda p:-p['score'])[:2]


if __name__=='__main__':
    import ast
    x,y,z = np.indices((64,)*3)+.5-32
    r = np.hypot(x,y)
    def band(v,a,b):
        return np.clip(np.minimum(v-a,b-v)+.5,0,1)
    def check(g,axis=2):
        items = propose(np.moveaxis(g,2,axis),2.)
        assert 1<=len(items)<=2 and items[0]['axis']==axis and items[0]['score']>.96
        code = items[0]['code']
        compile(code,'<generated>','exec')
        p = np.asarray(ast.literal_eval(code.split('.polyline(')[1].split(').close')[0]))/2
        return (p[:,::-1] if axis==0 else p),code
    height = band(z,-12.25,10.34)
    for axis in range(3):
        for bore,outer in ((6.3,14.71),(12.18,12.87)):
            p,_ = check(band(r,bore,outer)*height,axis)
            assert np.allclose([p.min(0),p.max(0)],[[bore,-12.25],[outer,10.34]],atol=.025)
    core = band(r,6.3,14.71)*height
    p,_ = check(np.maximum(core,band(r,6.3,18.24)*band(z,-7.22,3.14)))
    assert len(p)==8 and np.allclose(sorted(p[p[:,0]>17,1]),[-7.22,3.14],atol=.03)
    _,code = check(core*(1-band(r,8.2,11.45)*band(z,-3.22,5.14)))
    assert code.count('.polyline(')==2
    p,_ = check(band(r,6.3,14.71+.2*z)*height)
    assert np.allclose(p[p[:,0]>10,0],14.71+.2*p[p[:,0]>10,1],atol=.05)
    assert not propose((abs(x)<10)&(abs(y)<10)&(abs(z)<8),1.)
    print('6 fractional wall cases, step, annular void, taper and box control passed')

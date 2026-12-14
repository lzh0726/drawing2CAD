"""Fit 3-6 adjacent extrusions directly to an XYZ occupancy field."""
import numpy as np
from no_retrieval_extrude import _crossing, _solid, _wires


def _partitions(v):
    """Minimize expected voxel disagreement for a sequence of constant masks."""
    n = len(v)
    # For a block [a,b) each ray costs min(sum(p), length-sum(p)).
    # Subtracting length/2 per ray leaves the same optimum for every partition.
    prefix = np.zeros((n+1,v.shape[1]*v.shape[2]))
    np.cumsum(v.reshape(n,-1)-.5,axis=0,out=prefix[1:])
    cost = np.full((n+1,n+1),np.inf)
    for b in range(2,n+1):
        cost[:b-1,b] = -np.abs(prefix[b]-prefix[:b-1]).sum(1)
    best = np.full(n+1,np.inf)
    best[0] = 0.
    parent = []
    for k in range(1,min(6,n//2)+1):
        table = best[:,None]+cost
        parent.append(table.argmin(0))
        best = table.min(0)
        cuts = [n]
        for prev in reversed(parent):
            cuts.append(int(prev[cuts[-1]]))
        yield float(best[n]),cuts[::-1]


def _blocks(m):
    return m[1:,1:] & m[:-1,1:] & m[1:,:-1] & m[:-1,:-1]


def _clean(f,through):
    """Suppress isolated, uncertain speckles without closing slots or through holes."""
    m = f>=.5
    p = np.pad(m,1)
    neighbors = sum(p[y:y+len(f),x:x+len(f)].astype(int)
                    for x,y in ((0,1),(2,1),(1,0),(1,2)))
    f[(neighbors==4)&~through&~m&(f>.25)] = .75
    blocks = _blocks(p)
    thick = blocks[1:,1:]|blocks[1:,:-1]|blocks[:-1,1:]|blocks[:-1,:-1]
    f[m&~thick&((neighbors<2)|(f<.65))] = .25
    return f


def _compose(v,start,cuts,axis,step):
    through = v[start+cuts[0]:start+cuts[-1]].max(0)<.5
    sections,masks = [],[]
    hit,extra = 0,0
    for a,b in zip(cuts,cuts[1:]):
        slab = v[start+a:start+b]
        f = _clean(slab.mean(0),through)
        m = f>=.5
        if m.sum()<9 or not _blocks(m).any():
            return None
        if masks:
            overlap = m&masks[-1]
            if not _blocks(overlap).any() or overlap.sum()<.05*min(m.sum(),masks[-1].sum()):
                return None
            # Require an observed step; don't approximate a smooth taper by stairs.
            change = m.astype(float)-masks[-1]
            k = start+a
            observed = v[k:k+2].mean(0)-v[k-2:k].mean(0)
            if (change*observed).sum()<.20*max(4,abs(change).sum()):
                return None
        counts = (slab>=.5).sum(0)
        matched = counts[m].sum()
        hit += matched
        extra += m.sum()*(b-a)-matched
        masks.append(m)
        sections.append(f)
    score = float(hit/((v>=.5).sum()+extra))
    if score<.80:
        return None
    empty = np.zeros_like(masks[0])
    rays = [empty,*masks,empty]
    z = [k-len(v)/2+_crossing(v,k,rays[i]^rays[i+1],.5)
         for i,k in enumerate(start+np.array(cuts))]
    if min(np.diff(z))<1.1:
        return None
    parts = []
    for j,f in enumerate(sections):
        wires = _wires(f,.5)
        if not wires:
            return None
        parts.append(_solid(wires,axis,z[j],z[j+1],step))
    code = 'import cadquery as cq\nresult = '+parts[0]+'\n'
    code += ''.join('result = result.union('+p+')\n' for p in parts[1:])
    if len(code)<64000:
        return dict(code=code,axis=axis,score=score)


def propose(g,step):
    """Up to two distinct layer masks, ranked by hard IoU before wire simplification."""
    g = np.asarray(g,float)
    if g.shape not in ((32,)*3,(64,)*3) or not np.isfinite(g).all() or not np.isfinite(step) or step<=0:
        raise ValueError('Expected a finite 32³ or 64³ field and a positive cell size')
    total = (g>=.5).sum()
    if not total:
        return []
    simple = np.inf
    penalty = .002*total
    alternatives = []
    for axis in range(3):
        v = np.moveaxis(g,axis,0)
        mass = (v>=.5).sum((1,2))
        active = np.flatnonzero(mass>=max(8,.025*mass.max()))
        if len(active)<2 or np.any(np.diff(active)>1):
            continue
        start,end = int(active[0]),int(active[-1]+1)
        # Count material outside the support as missed, on the same full grid
        # for every axis. Don't spend three layers on a rotated simple object.
        outside = (v[:start]-.5).sum()+(v[end:]-.5).sum()
        for loss,cuts in _partitions(v[start:end]):
            cost = loss+outside+penalty*len(cuts)
            if len(cuts)<=3:
                simple = min(simple,cost)
            else:
                alternatives.append((cost,axis,start,cuts))
    candidates = {}
    for cost,axis,start,cuts in sorted(alternatives):
        if cost>=simple:
            break
        if axis not in candidates:
            item = _compose(np.moveaxis(g,axis,0),start,cuts,axis,step)
            if item:
                candidates[axis] = item
    return sorted(candidates.values(),key=lambda p:(-p['score'],len(p['code'])))[:2]


if __name__=='__main__':
    x,y = np.indices((64,64))+.5-32
    g = np.zeros((64,)*3)
    assert not propose(g,.5)
    for j,(a,b,r) in enumerate(((9,17,9),(17,29,7),(29,39,5),(39,53,3))):
        mask = (abs(x)<26-2*j)&(abs(y)<24-j)&((x-2)**2+(y+1)**2>r*r)
        g[:,:,a:b] = mask[:,:,None]
        if j<2:
            continue
        for axis,plane in enumerate(('YZ','XZ','XY')):
            p = propose(np.moveaxis(g,2,axis),.5)[0]
            assert p['axis']==axis and p['score']==1.
            code = p['code']
            compile(code,'<candidate>','exec')
            assert code.count('.union(')==j and code.count('.circle(')==j+1
            for lo,hi in zip((9,17,29,39),(17,29,39,53)):
                if lo>=b:
                    break
                origin = [0.,0.,0.]
                origin[axis] = ((hi if axis==1 else lo)-32)*.5
                assert f"'{plane}', origin={tuple(origin)}" in code
                assert f'.extrude({(hi-lo)*.5})' in code

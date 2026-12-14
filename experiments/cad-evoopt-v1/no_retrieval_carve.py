"""Intersect orthogonal through profiles fitted to a single XYZ occupancy field."""
import numpy as np
from no_retrieval_extrude import _solid, _wires


def _raster(wires,n):
    """Check the fitted sketch at cell centres, after simplifying the wires."""
    x,y = np.indices((n,n))+.5-n/2
    mask = np.zeros((n,n),bool)
    for kind,p in wires:
        if kind=='circle':
            a,b,r = p
            inside = (x-a)**2+(y-b)**2<=r*r
        else:
            inside = np.zeros_like(mask)
            for (a,b),(c,d) in zip(p,np.roll(p,-1,0)):
                if b!=d:
                    inside ^= ((b>y)!=(d>y)) & (x<a+(c-a)*(y-b)/(d-b))
        if mask.any() and (inside & ~mask).any():
            return None
        mask ^= inside
    return mask


def _profiles(g,level,robust):
    # A single stray occupied voxel can close an entire bore under max projection.
    # Also try requiring a pair of adjacent occupied cells on each ray.
    rays = []
    for axis in range(3):
        v = np.moveaxis(g,axis,0)
        rays.append(np.minimum(v[:-1],v[1:]).max(0) if robust else v.max(0))
    if robust:
        # Only average material along portions of the ray allowed by both
        # transverse projections. This preserves slots in a stepped envelope.
        support = [np.expand_dims(r>=level,i) for i,r in enumerate(rays)]
        for i in range(3):
            allowed = support[(i+1)%3] & support[(i+2)%3]
            count = allowed.sum(i)
            mean = (g*allowed).sum(i)/np.maximum(1,count)
            rays[i] = np.where(count>0,.65*mean+.35*rays[i],rays[i])
    return rays


def _fit(g,hard,level,robust,step):
    n = len(g)
    profiles = {}
    for axis,field in enumerate(_profiles(g,level,robust)):
        wires = _wires(field,level)
        if not wires:
            continue
        mask = _raster(wires,n)
        if mask is None or mask.sum()<4:
            continue
        # Extend both ends past the workpiece. No coincident cutter end faces.
        expr = _solid(wires,axis,-n/2-2,n/2+2,step)
        profiles[axis] = (np.expand_dims(mask,axis),expr)
    if len(profiles)<2:
        return []

    def iou(s):
        return float((s&hard).sum()/(s|hard).sum())

    # Bound single prisms by their occupied axial interval for a fair comparison.
    singles = []
    for axis,(mask,_) in profiles.items():
        occupied = hard.sum(tuple(i for i in range(3) if i!=axis))
        used = np.flatnonzero(occupied>=max(1,.02*occupied.max()))
        depth = np.zeros(n,bool)
        depth[used[0]:used[-1]+1] = True
        singles.append(iou(mask & np.expand_dims(depth,tuple(i for i in range(3) if i!=axis))))
    base = max(singles)
    candidates = []
    for axes in ((0,1),(0,2),(1,2),(0,1,2)):
        if not all(a in profiles for a in axes):
            continue
        shape,expr = profiles[axes[0]]
        for a in axes[1:]:
            mask,other = profiles[a]
            shape = shape & mask
            expr += '.intersect('+other+')'
        score = iou(shape)
        if score>=.80 and score>base+.002 and len(expr)<63000:
            code = 'import cadquery as cq\nresult = '+expr+'\n'
            candidates.append((dict(code=code,score=score,axis=axes[0],axes=list(axes)),shape))
    return candidates


def propose(g,step):
    """Return up to two distinct hypotheses. Score is grid IoU, not CAD truth."""
    g = np.asarray(g,float)
    if g.shape not in ((32,)*3,(64,)*3) or not np.isfinite(g).all() or not np.isfinite(step) or step<=0:
        raise ValueError('Expected a finite 32³ or 64³ field and a positive cell size')
    if g.max()<.2:
        return []
    level = min(.5,.55*float(g.max()))
    hard = g>=level
    if hard.sum()<16:
        return []
    fits = _fit(g,hard,level,False,step)+_fit(g,hard,level,True,step)
    selected = []
    for item,shape in sorted(fits,key=lambda t:(-t[0]['score'],len(t[0]['code']))):
        if selected and item['score']<selected[0][0]['score']-.02:
            break
        if any((shape^s).sum()<=.003*(shape|s).sum() for _,s in selected):
            continue
        selected.append((item,shape))
        if len(selected)==2:
            break
    return [item for item,_ in selected]


if __name__=='__main__':
    import ast
    for n in (32,64):
        x,y,z = np.indices((n,)*3)+.5-n/2
        box = (abs(x)<14)&(abs(y)<12)&(abs(z)<10)
        bore_x = (y-4)**2+(z+3)**2<3**2
        bore_y = (x+5)**2+(z-4)**2<3**2
        bore_z = (x-6)**2+(y+5)**2<4**2
        assert not propose(box,2)
        assert not propose(box&~bore_z,2)
        assert not propose(box&~((abs(x)<9)&(abs(y)<8)&(abs(z)<7)),2)
        for g,axes in [(box&~bore_x&~bore_y,[0,1]),
                       (box&~bore_x&~bore_y&~bore_z,[0,1,2]),
                       (box&~((x>3)&(z>2))&~((y<-4)&(z<-2)),[0,1])]:
            out = propose(g,2.)
            p = out[0]
            assert len(out)<=2 and p['score']>.98 and p['axes']==axes
            compile(p['code'],'<carve>','exec')
            if len(axes)==3:
                centers = [ast.literal_eval(s.split(')')[0]) for s in p['code'].split('.moveTo(')[1:]]
                assert np.allclose(centers,[(8.,-6.),(-10.,8.),(12.,-10.)])
    soft = .1+.8*(box&~bore_x&~bore_y&~bore_z)
    for a in range(3):
        soft = .5*soft+.25*(np.roll(soft,1,a)+np.roll(soft,-1,a))
    noisy = np.clip(soft+np.random.default_rng(42).normal(0,.07,soft.shape),0,1)
    p = propose(noisy,2.)[0]
    assert p['score']>.96 and p['code'].count('.circle(')==3
    print('6 orthogonal profiles, 6 abstentions and 1 noisy three-bore check passed')

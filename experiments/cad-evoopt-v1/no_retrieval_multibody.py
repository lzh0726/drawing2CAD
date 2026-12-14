"""Reconstruct a single solid whose intermediate sections may be disconnected."""
import numpy as np

from no_retrieval_carve import _raster
from no_retrieval_extrude import _crossing, _solid, _wires
from no_retrieval_layers import _partitions
from no_retrieval_revolve import _component


def _compose(v,cuts,axis,step):
    n = len(v)
    layers = []
    nodes = []
    links = []
    fitted = np.zeros(v.shape,bool)
    for j,(a,b) in enumerate(zip(cuts,cuts[1:])):
        f = v[a:b].mean(0)
        left = f>=.5
        area = left.sum()
        while left.any():
            part = _component(left)
            if part.sum()<6:
                break
            if len(nodes)>=10:
                return
            left &= ~part
            # Keep fractional boundary values while excluding other islands.
            field = np.where((f>=.5)&~part,0.,f)
            wires = _wires(field,.5)
            if not wires:
                return
            mask = _raster(wires,n)
            if mask is None or (mask&fitted[a]).any():
                return
            fitted[a:b] |= mask
            links.append([])
            for k,(level,other,_) in enumerate(nodes):
                if level==j-1 and (mask&other).sum()>=4:
                    links[k].append(len(nodes))
                    links[-1].append(k)
            nodes.append((j,mask,wires))
        if not fitted[a].any() or left.sum()>.03*area:
            return
        layers.append(fitted[a])
    # Keep connected sections only for thin caps or walls.
    if len(nodes)==len(layers) and (len(layers)<3 or min(np.diff(cuts))>2):
        return
    order = [0]
    for k in order:
        order.extend(t for t in links[k] if t not in order)
    if len(order)!=len(nodes):
        return
    hard = v>=.5
    score = float((fitted&hard).sum()/(fitted|hard).sum())
    if score<.80:
        return
    empty = np.zeros((n,n),bool)
    masks = [empty,*layers,empty]
    z = [k-n/2+_crossing(v,k,masks[i]^masks[i+1],.5) for i,k in enumerate(cuts)]
    if min(np.diff(z))<.35:
        return
    # Each union touches an already built part, even when a later cap bridges two posts.
    parts = [_solid(w,axis,z[j],z[j+1],step) for j,_,w in (nodes[k] for k in order)]
    code = 'import cadquery as cq\nresult = '+parts[0]+'\n'
    code += ''.join('result = result.union('+p+')\n' for p in parts[1:])
    if len(code)<64000:
        return dict(code=code,axis=axis,score=score),np.moveaxis(fitted,0,axis)


def propose(g,step):
    """Return at most two distinct programs. Score is rasterized grid IoU."""
    g = np.asarray(g,float)
    if g.shape not in ((32,)*3,(64,)*3) or not np.isfinite(g).all() or not np.isfinite(step) or step<=0:
        raise ValueError('Expected a finite 32³ or 64³ field and a positive cell size')
    total = (g>=.5).sum()
    if total<16:
        return []
    candidates = []
    for axis in range(3):
        v = np.moveaxis(g,axis,0)
        mass = (v>=.5).sum((1,2))
        active = np.flatnonzero(mass>=max(6,.01*mass.max()))
        if len(active)<2 or np.any(np.diff(active)>1):
            continue
        start,end = active[0],active[-1]+1
        # The shared DP requires two samples per segment. Double only the
        # axial samples so one-cell caps are eligible, then fit at native scale.
        options = _partitions(v[start:end].repeat(2,axis=0))
        _,cuts = min(options,key=lambda p:p[0]+.004*total*len(p[1]))
        # A single extrusion along any axis supersedes stepped approximations.
        if len(cuts)<3:
            if mass[start:end].sum()>=.995*total:
                return []
            continue
        item = _compose(v,start+np.asarray(cuts)//2,axis,step)
        if item:
            candidates.append(item)
    selected = []
    for item,mask in sorted(candidates,key=lambda p:(-p[0]['score'],len(p[0]['code']))):
        if selected and item['score']<selected[0][0]['score']-.02:
            break
        if not any((mask^m).sum()<=.003*total for _,m in selected):
            selected.append((item,mask))
    return [q for q,_ in selected[:2]]


def self_test(return_cases=False):
    """Return 30 boolean fields on request, otherwise run the grid checks."""
    x,y,z = np.indices((64,)*3)+.5-32
    box = (abs(x)<21)&(abs(y)<18)&(abs(z)<14)
    posts = ((abs(x-12)<5)&(abs(y-10)<4))|((abs(x+12)<5)&(abs(y+10)<4))
    holes = ((x-12)**2+(y-10)**2<9)|((x+12)**2+(y+10)**2<9)
    cases = []
    for w in (1,2):
        base,top = z<-14+w,z>14-w
        side = (abs(x)>21-w)|(abs(y)>18-w)
        opening = (abs(x)<10)&(abs(y)<11)&(z>0)
        for shape in (base|posts,base|(posts&~holes),base|top|posts,
                      base|side|posts,(base|side|top)&~opening):
            cases.extend(np.moveaxis(box&shape,2,axis) for axis in range(3))
    if return_cases:
        return cases
    assert not propose(box,1.) and not propose(box&posts,1.)
    assert not propose((x*x+y*y<20**2)&(abs(z)<4),1.)
    for g in cases:
        items = propose(g,1.)
        assert 1<=len(items)<=2 and items[0]['score']==1.
        for q in items:
            compile(q['code'],'<multibody>','exec')
            assert 1<=q['code'].count('.union(')<=9


if __name__=='__main__':
    self_test()
    print('30 synthetic grid fits and three abstention checks passed')

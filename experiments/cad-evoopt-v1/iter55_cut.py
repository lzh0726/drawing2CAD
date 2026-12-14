"""Replay two-out-of-three cut decisions in the original CAD coordinate frame."""
import itertools
import numpy as np
from iter32_grid import bounds,N,STEP,SCREEN,TRI,measured
from iter36_retry import retry


def frame(blob,mask,grid):
    # Use the original candidate mesh, with the same camera fit as the material labels.
    v=measured(blob,mask)
    occ=retry(blob,mask)[1] if v is None else v[0]
    assert occ is not None and np.array_equal(grid,occ)
    m=np.frombuffer(blob,dtype=TRI,offset=84)['points'].astype(float)
    lo,hi=m.min((0,1)),m.max((0,1))
    center=(lo+hi)/2
    p=m-center
    uv=np.einsum('vi,aki->avk',p.reshape(-1,3),SCREEN,optimize=False)
    ext=np.stack((uv.min(1),uv.max(1)),1)
    factor=(bounds(mask)*ext).sum()/np.square(ext).sum()
    assert factor>0 and np.isfinite(factor)
    a,b,c=p.transpose(1,0,2)
    vol=abs(np.sum(np.cross(a,b)*c))/6
    return center,hi-lo,vol,float(STEP/factor)


def intersections(votes):
    boxes=set()
    for a,b in itertools.combinations([v for v in votes if v is not None],2):
        lo=np.maximum(a[:3],b[:3])
        hi=np.minimum(a[3:],b[3:])
        if np.all(lo<hi):boxes.add(tuple(map(int,[*lo,*hi])))
    def contains(a,b):
        return all(a[k]<=b[k] and a[k+3]>=b[k+3] for k in range(3))
    return sorted(a for a in boxes if not any(contains(b,a) for b in boxes if b!=a))


def append(code,votes,center,step):
    for box in intersections(votes):
        lo,hi=np.asarray(box,dtype=float).reshape(2,3)
        assert np.all((0<=lo)&(lo<hi)&(hi<=N))
        size=tuple(((hi-lo)*step).tolist())
        origin=tuple((center+((lo+hi)/2-N/2)*step).tolist())
        code+=f"\nresult = result.cut(cq.Workplane('XY').box{size!r}.translate({origin!r}))"
    return code


def execute(bridge,code):
    try:
        ret=bridge.sandbox_run(dict(exec_render=True,code=code,render_views=False,cand_timeout=90),timeout=135)
    except bridge.OCCTCandidateError:
        return None
    if not ret.get('ok') or not ret['report']['valid_single']:return None
    return ret['report']


def check(bridge):
    import iter54_repeat as exp
    rng=np.random.default_rng(42)
    g=rng.random((32,)*3)
    for _ in range(48):
        boxes=[np.r_[rng.integers(0,16,3),rng.integers(16,32,3)] for _ in range(3)]
        b=g.copy()
        for v in intersections(boxes):b=exp.prior.edit(b,v)
        assert np.array_equal(b,exp.vote(g,boxes))
    c=np.array([7.,-3.,18.])
    raw="import cadquery as cq\nresult=cq.Workplane('XY').box(20,16,8).translate((7,-3,18))"
    tool=[14,14,16,18,18,32]
    assert intersections([tool,tool,tool])==[tuple(tool)]
    code=append(raw,[tool,tool,None],c,1.)
    a=execute(bridge,code)
    assert a and np.allclose(a['center'],c,atol=1.e-6)
    assert abs(a['volume']-(20*16*8-4*4*4))<1.e-5
    # A cut at one end checks the sign, center convention and X/Y distinction.
    edge=[20,0,0,32,32,32]
    b=execute(bridge,append(raw,[edge,None,edge],c,1.5))
    assert b and np.allclose(b['dimensions'],[16,16,8],atol=1.e-6)
    assert np.allclose(b['center'],[5,-3,18],atol=1.e-6)
    split=[15,0,0,17,32,32]
    assert execute(bridge,append(raw,[None,split,split],c,1.)) is None

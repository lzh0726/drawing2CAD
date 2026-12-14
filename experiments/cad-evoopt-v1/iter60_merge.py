"""Build an additive Boolean common to two training neighbours in A's render frame."""
import textwrap
import numpy as np
from iter55_cut import append,execute


def merge(codes,frames):
    # Transverse and longitudinal units both use the original eight-view camera fit.
    dest,_,_,unit=frames[0]
    parts=['import cadquery as cq']
    for j,(code,(c,_,_,step)) in enumerate(zip(codes,frames,strict=True)):
        parts.extend([f'def piece{j}():',textwrap.indent(code,'    '),'    return result'])
        parts.append(f'v = piece{j}()')
        parts.append('solids = v.solids().vals() if isinstance(v,cq.Workplane) else v.Solids()')
        parts.append('if len(solids)!=1: raise ValueError("piece")')
        parts.append(f'p{j} = solids[0]')
        if j:
            parts.append(f'p{j} = p{j}.translate({tuple((-c).tolist())!r}).scale({float(unit/step)!r}).translate({tuple(dest.tolist())!r})')
    parts.extend(['overlap = p1.intersect(p2)',
                  'if not overlap.isValid() or not overlap.Solids(): raise ValueError("overlap")',
                  'result = cq.Workplane("XY").newObject([p0.fuse(overlap).clean()])'])
    return '\n'.join(parts)


def check(bridge):
    def fixture(d,c):
        return f'import cadquery as cq\nresult = cq.Workplane("XY").box{d!r}.translate({c!r})'
    center=np.array([12.,-6.,20.])
    c1=np.array([6.,4.,1.])
    c2=np.array([-15.,4.,10.])
    frames=[(center,None,None,1.),(c1,None,None,2.),(c2,None,None,.5)]
    codes=[fixture((16,8,4),tuple(c.tolist())) for c in (center,c1,c2)]
    codes[1]=fixture((16,32,8),tuple(c1.tolist()))
    codes[2]=fixture((4,6,2),tuple(c2.tolist()))
    fused=merge(codes,frames)
    result=execute(bridge,fused)
    # B and C become 8x16x4 and 8x12x4. Their intersection adds two 8x2x4 strips.
    assert result and abs(result['volume']-640)<1.e-5 and np.allclose(result['dimensions'],[16,12,4])
    assert np.allclose(result['center'],center)
    slot=[15,13,0,17,19,32]
    cut=execute(bridge,append(fused,[slot,slot],center,1.))
    assert cut and abs(cut['volume']-(640-48))<1.e-5
    assert np.allclose(cut['center'],center)

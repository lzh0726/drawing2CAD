"""Propose one axis-aligned through cut using fractional material in a common grid."""
import numpy as np


N=32
TOP,BOTTOM=np.triu_indices(N+1,2)


def _rectangles(free):
    # For each row interval find full horizontal runs. Keep only maximal rectangles
    # so a large ambiguous void cannot be trimmed just to pass the removal cap.
    bad=np.pad(~free,((1,1),(0,0)),constant_values=True)
    vertical=bad.cumsum(0,dtype=np.int16)
    runs=vertical[TOP]==vertical[BOTTOM]
    transitions=np.diff(runs.view(np.int8),axis=1,prepend=np.int8(0),append=np.int8(0))
    idx,left=np.nonzero(transitions==1)
    right=np.nonzero(transitions==-1)[1]
    top,bottom=TOP[idx],BOTTOM[idx]
    horizontal=np.pad(bad.cumsum(1,dtype=np.int16),((0,0),(1,0)))
    ok=(right-left>=2)&(right-left<N)&(bottom-top<N)
    for row in (top,bottom+1):
        ok&=horizontal[row,left]!=horizontal[row,right]
    return tuple(v[ok] for v in (top,left,bottom,right))


def propose(occ,hint):
    """Return (x0,y0,z0,x1,y1,z1) with exclusive ends, or None.

    Each cut ray must have less than 25% supported material. Any nontrivial
    occupied cell with at least half its material supported vetoes the ray,
    including a thin floor under an otherwise empty pocket. Compare fractions
    to the local candidate, never to a fixed 0.5 voxel occupancy threshold.
    """
    occ,hint=np.asarray(occ,dtype=float),np.asarray(hint,dtype=float)
    if occ.shape!=(N,N,N) or hint.shape!=occ.shape:raise ValueError('Expected two 32 cubed grids')
    total=occ.sum()
    if total<=0:return None
    common=np.minimum(occ,hint)
    support=(occ>1.e-5)&(hint>=.5*occ)
    best,answer=0.,None
    for axis in range(3):
        mass=occ.sum(axis)
        overlap=common.sum(axis)
        free=(overlap<.25*mass)&~support.any(axis)
        if free.sum()<4:continue
        t,l,b,r=_rectangles(free)
        if not len(t):continue
        def integral(a):
            p=np.pad(a.cumsum(0).cumsum(1),((1,0),(1,0)))
            return p[b,r]-p[b,l]-p[t,r]+p[t,l]
        removed=integral(mass)
        # Exact decrease in sum(abs(occ-hint)) after emptying this box.
        gain=removed-2*integral(overlap)
        gain[(removed<.01*total)|(removed>.30*total)]=0.
        k=gain.argmax()
        if gain[k]>best:
            best=gain[k]
            start,end=[int(t[k]),int(l[k])],[int(b[k]),int(r[k])]
            start.insert(axis,0)
            end.insert(axis,N)
            answer=tuple(start+end)
    return answer

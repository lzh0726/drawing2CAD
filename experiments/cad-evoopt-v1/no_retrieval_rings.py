"""Visible axial circular rims in eight registered orthographic views.

Coordinates are in common camera pixels around the box center. A detected rim
alone says nothing about material side or whether a hole goes through.
"""
import numpy as np
from iter27_planes import D, SCREEN


def _walk(mask):
    """Trace triples along black contours at several arc lengths."""
    y, x = np.where(mask)
    if len(x) < 15:
        return None
    xy = np.column_stack((x, y))
    offsets = np.array([(1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1)])
    index = np.full((258,258), -1, int)
    index[y+1,x+1] = np.arange(len(x))
    adjacent = index[y[:,None]+1+offsets[:,1],x[:,None]+1+offsets[:,0]]
    src, direction = np.where(adjacent >= 0)
    if len(src) == 0:
        return None
    edge = np.zeros_like(adjacent)
    edge[src,direction] = np.arange(len(src))
    dst = adjacent[src,direction]
    # At each new pixel start just clockwise of the edge we came from.
    dirs = (direction[:,None] + np.arange(5,13)) % 8
    valid = adjacent[dst[:,None],dirs] >= 0
    nxt = edge[dst,dirs[np.arange(len(src)),valid.argmax(1)]]
    ids = np.arange(len(src))
    # Binary lifting lets us sample long arcs without a per-pixel Python loop.
    powers = [nxt]
    for _ in range(6):
        powers.append(powers[-1][powers[-1]])
    triples = []
    for step in (5,9,16,27,44,72):
        jump = ids
        for bit,p in enumerate(powers):
            if step & (1 << bit):
                jump = p[jump]
        start = ids[::max(1,len(ids)//1600)]
        mid = jump[start]
        triples.append(np.column_stack((src[start],src[mid],src[jump[mid]])))
    return xy[np.concatenate(triples)]-127.5


def _support(circles, projection, ink, n):
    angles = np.arange(n)*(2*np.pi/n)
    unit = np.column_stack((np.cos(angles),np.sin(angles))) @ projection.T
    center = circles[:,:2] @ projection.T
    uv = np.floor(center[:,None,:]+128+circles[:,None,2:]*unit).astype(int)
    x,y = uv.transpose(2,0,1)
    good = (x>=0)&(x<256)&(y>=0)&(y<256)
    return (ink[y.clip(0,255),x.clip(0,255)]*good).mean(1)


def _arcs(triples, matrix, ink):
    # At fixed axial height the inverse projection of a circle is a
    # translated circle. It need not be a closed, unoccluded contour.
    a,b,c = (triples @ np.linalg.inv(matrix).T).transpose(1,0,2)
    u,v = a-b,c-b
    det = u[:,0]*v[:,1]-u[:,1]*v[:,0]
    uu,vv = (u*u).sum(1),(v*v).sum(1)
    keep = (det**2 > .14*uu*vv)&(uu>10)&(vv>10)
    q = (vv[keep,None]*u[keep]-uu[keep,None]*v[keep])/(2*det[keep,None])
    offset = np.column_stack((-q[:,1],q[:,0]))
    radius = np.linalg.norm(offset,axis=1)
    circles = np.column_stack((b[keep]+offset,radius))
    circles = circles[(radius>=5)&(radius<165)]
    if not len(circles):
        return np.empty((0,3))
    score = _support(circles,matrix,ink,36)
    chosen = []
    for i in np.argsort(-score)[:250]:
        if score[i] < .56:
            break
        if chosen and np.any(np.max(abs(circles[chosen]-circles[i]),axis=1)<2):
            continue
        chosen.append(i)
        if len(chosen)==16:
            break
    return circles[chosen]


def detect(gray):
    """Return up to ten multi-view supported rims. View indices are zero-based."""
    gray = np.asarray(gray)
    if gray.shape!=(8,256,256) or gray.dtype!=np.uint8:
        raise ValueError('expected ordered 8x256x256 uint8 gray images')
    mask = gray<32
    triples = [_walk(m) for m in mask]
    pad = np.pad(mask, ((0,0),(1,1),(1,1)))
    near = np.logical_or.reduce([pad[:,y:y+256,x:x+256] for y in range(3) for x in range(3)])
    ink = .43*mask+.57*near
    result = []
    for axis in range(3):
        other = [a for a in range(3) if a!=axis]
        proj = SCREEN[:,:,other]
        signs = D[:,other]/D[:,axis,None]
        arcs = [_arcs(t,m,f) if t is not None else np.empty((0,3))
                for t,m,f in zip(triples,proj,ink)]
        hypotheses = []
        for i,ci in enumerate(arcs):
            for j in range(i):
                ds = signs[j]-signs[i]
                if not ds.any():
                    continue
                p,q = np.where(abs(ci[:,None,2]-arcs[j][:,2])<2)
                a,b = ci[p],arcs[j][q]
                diff = a[:,:2]-b[:,:2]
                h = (diff@ds)/(ds@ds)
                ok = (abs(h)<160)&(np.linalg.norm(diff-h[:,None]*ds,axis=1)<2)
                center = (a[:,:2]+b[:,:2]+h[:,None]*(signs[i]+signs[j]))*.5
                hypotheses.append(np.column_stack((center,h,(a[:,2]+b[:,2])*.5))[ok])
        hyp = np.concatenate(hypotheses)
        if not len(hyp):
            continue
        scores = np.array([_support(np.column_stack((hyp[:,:2]-hyp[:,2:3]*s,hyp[:,3])),m,f,96)
                           for s,m,f in zip(signs,proj,ink)])
        # Opposite cameras share the same projected rays and only vote once.
        distinct = np.array([scores[(signs==s).all(1)].max(0)
                             for s in np.unique(signs,axis=0)])
        best = np.sort(distinct,axis=0)[-3:]
        for k in np.flatnonzero((best[0]>.49)&(best.mean(0)>.65)):
            point = np.zeros(3)
            point[other] = hyp[k,:2]
            point[axis] = hyp[k,2]
            result.append(dict(axis=axis,center=point.tolist(),radius=float(hyp[k,3]),
                               confidence=float(best[:,k].mean()),
                               views=np.flatnonzero(scores[:,k]>.49).tolist()))
    answer = []
    for ring in sorted(result,key=lambda r:-r['confidence']):
        if any(r['axis']==ring['axis'] and abs(r['radius']-ring['radius'])<2.5 and
               np.linalg.norm(np.subtract(r['center'],ring['center']))<3 for r in answer):
            continue
        answer.append(ring)
        if len(answer)==10:
            break
    return answer

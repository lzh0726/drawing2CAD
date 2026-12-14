"""Estimate material in (B intersect C) minus A before reducing to a 32-cubed grid."""
import numpy as np
from numba import njit
from iter5_interval import events
from iter55_cut import intersections


@njit(nogil=True)
def depth(a,b,c,sub):
    side=32*sub
    parts=[events(v,side) for v in (a,b,c)]
    add=np.zeros((32,32,32),np.float64)
    odd=0
    for i in range(side*side):
        if parts[1][0][i]<0 or parts[2][0][i]<0:continue
        crossings=[]
        valid=True
        for j in range(3):
            heads,links,z=parts[j]
            m=heads[i]
            count=0
            while m>=0:
                crossings.append((z[m],1<<j))
                count+=1
                m=links[m]
            if count%2:valid=False
        if not valid:
            odd+=1
            continue
        crossings.sort()
        mask=0
        prev=0.
        x,y=i//side//sub,i%side//sub
        for u,flag in crossings:
            if mask==6 and u>prev:
                for k in range(max(0,int(prev)),min(32,int(u)+1)):
                    add[x,y,k]+=min(u,k+1.)-max(prev,float(k))
            mask^=flag
            prev=u
    return add/(sub*sub),odd


def estimate(vertices,steps,volume,sub):
    # Use continuous depth on the shortest dimension of the B/C overlap.
    lo=np.maximum(*(v.min((0,1)) for v in vertices[1:]))
    hi=np.minimum(*(v.max((0,1)) for v in vertices[1:]))
    if np.any(hi<=lo):return 0.,0
    perm=np.argsort(lo-hi)
    meshes=[np.ascontiguousarray(v[:,:,perm]*[sub,sub,1.]) for v in vertices]
    extra,odd=depth(*meshes,sub)
    extra=extra.transpose(np.argsort(perm))
    for votes in steps:
        for box in intersections(votes):
            extra[tuple(slice(i,j) for i,j in zip(box[:3],box[3:]))]=0.
    return float(extra.sum()/volume),int(odd)


def check():
    corners=np.array([[i,j,k] for i in (0,1) for j in (0,1) for k in (0,1)],float)
    faces=np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]])
    box=corners[faces]
    a=box*[12.,8.,.4]+[4.,4.,10.]
    b=box*[12.,8.,.4]+[4.,4.,10.5]
    c=box*[16.,4.,.4]+[3.,4.,10.6]
    for perm in ([0,1,2],[1,2,0],[2,0,1]):
        p,q,r=[v[:,:,perm] for v in (a,b,c)]
        spec=[np.asarray(t)[perm].tolist() for t in ([4,4,0],[10,8,32])]
        cut=spec[0]+spec[1]
        for parts,votes,want in [([p,p,p],[],0.),([p,p,q],[],0.),([p,q,q],[],1.),
                              ([p,q,r],[],.375),([p,r,q],[[cut,cut]],.1875)]:
            got,odd=estimate(parts,votes,38.4,3)
            assert odd==0 and abs(got-want)<1.e-10
    # A fully contained inside two identical bodies must be subtracted only once.
    v=box*[12.,8.,1.]+[4.,4.,10.]
    assert abs(estimate([a,v,v],[],38.4,4)[0]-1.5)<1.e-10

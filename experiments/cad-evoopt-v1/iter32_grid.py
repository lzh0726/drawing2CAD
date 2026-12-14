"""Image-registered partial-volume labels from training meshes only."""
import numpy as np
from numba import njit
from iter27_planes import SCREEN
from iter5_interval import events
from iter5_voxel import TRI

N=32
STEP=np.sqrt(2.)*256/N


def bounds(masks):
    """Bounding edges in original pixels, from 32x32 area-averaged foreground."""
    active=masks.reshape(8,32,32)>10
    assert active.any((1,2)).all()
    axes=np.stack([active.any(1),active.any(2)],-1)
    return 8*np.stack([axes.argmax(1)-15.5,15.5-axes[:,::-1].argmax(1)],1)


@njit(nogil=True)
def integrate(f,sub):
    # Average sub-pixel rays in XY; integrate solid intervals exactly in Z.
    side=N*sub
    heads,links,depth=events(f,side)
    occ=np.zeros((N,N,N),np.float32)
    odd=0
    for i in range(len(heads)):
        j=heads[i]
        if j<0:continue
        cross=[]
        while j>=0:
            cross.append(depth[j])
            j=links[j]
        if len(cross)%2:
            odd+=1
            continue
        cross.sort()
        x,y=i//side//sub,i%side//sub
        for j in range(0,len(cross),2):
            a,b=cross[j],cross[j+1]
            for k in range(max(0,int(a)),min(N,int(b)+1)):
                occ[x,y,k]+=min(k+1.,b)-max(float(k),a)
    return occ/(sub*sub),odd


def fraction(vertices,sub=4):
    """Vertices in image pixels wrt AABB center; use continuous intervals on thinnest axis."""
    size=np.ptp(vertices.reshape(-1,3),axis=0)
    order=np.argsort(-size)
    t=vertices[:,:,order]/STEP+N/2
    t[:,:,:2]*=sub
    occ,odd=integrate(np.ascontiguousarray(t),sub)
    return np.ascontiguousarray(occ.transpose(np.argsort(order))),odd


def measured(blob,mask):
    if not blob or len(blob)<=84 or len(blob)!=84+50*int.from_bytes(blob[80:84],'little'):return
    m=np.frombuffer(blob,dtype=TRI,offset=84)['points'].astype('float64')
    if not np.isfinite(m).all():return
    p=m-(m.max((0,1))+m.min((0,1)))*.5
    corners=np.einsum('vi,aki->avk',p.reshape(-1,3),SCREEN,optimize=False)
    projected=np.stack((corners.min(1),corners.max(1)),1)
    if not projected.any():return
    obs=bounds(mask)
    scale=(obs*projected).sum()/np.square(projected).sum()
    err=float(abs(obs-scale*projected).max())
    p*=scale
    if err>10 or np.abs(p).max()>STEP*N/2:return
    a,b,c=p.transpose(1,0,2)
    volume=abs(np.sum(np.cross(a,b)*c))/(6*STEP**3)
    if volume<=0:return
    g,odd=fraction(p)
    error=float(abs(g.sum()/volume-1))
    if odd>80 or error>.12 or g.max()<=0:return
    return np.rint(255*np.clip(g,0.,1.)).astype('uint8'),err,error


def agreement(volume,peers):
    """Partial-volume intersection over union. One predicted query, several fixed CAD neighbors."""
    assert volume.ndim==4 and peers.ndim==5 and len(volume)==len(peers)
    x,y=volume[:,None],peers
    shared=np.minimum(x,y).sum((2,3,4),dtype='float64')
    den=x.sum((2,3,4),dtype='float64')+y.sum((2,3,4),dtype='float64')-shared
    return shared/np.maximum(den,1.e-12)

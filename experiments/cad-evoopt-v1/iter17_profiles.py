"""Volume marginals on centroid-relative axes, in iter5_interval inertia units."""
import numpy as np

TRI=np.dtype([('normal','<f4',(3,)),('points','<f4',(3,3)),('attr','<u2')])
CUTS=np.linspace(-1.5,1.5,17)[1:-1]


def _cdf(coords,flux,thresholds):
    # div(min(x-s,0) e_x) = 1[x<s]. Integrate the field on oriented triangles.
    # With a<=b<=c, clip off the triangle at a (s<=b) or subtract the one at c.
    a,b,c=np.sort(coords,axis=1).T[:,:,None]
    left=thresholds<=b
    height=np.minimum(0.,np.where(left,a-thresholds,thresholds-c))
    denom=3*(c-a)*np.where(left,b-a,c-b)
    term=np.divide(height**3,denom,out=np.zeros_like(height),where=denom>0)
    term+=np.where(left,0.,(a+b+c)/3-thresholds)
    return np.einsum('i,ij->j',flux,term)


def profile(raw: bytes):
    """Return a (3,16) volume histogram or None for unusable binary STL."""
    if not raw or not 84<len(raw)==84+50*int.from_bytes(raw[80:84],'little'):return None
    v=np.frombuffer(raw,dtype=TRI,offset=84)['points'].astype(float)
    if not np.isfinite(v).all():return None
    low=v.min((0,1))
    size=v.max((0,1))-low
    if size.min()<=0:return None
    v=(v-low-size*.5)/size.max()
    a,b,c=v.transpose(1,0,2)
    normals=np.cross(b-a,c-a)
    w=np.einsum('ij,ij->i',a,normals)
    vol6=w.sum()
    if not 0<abs(vol6)<=6.0006*np.prod(size/size.max()):return None
    sums=v.sum(1)
    # A closed surface has zero net flux and all three volume integrals agree.
    if np.max(abs(normals.sum(0))*size/size.max())>1.e-4*abs(vol6):return None
    if not np.allclose(sums.T@normals/vol6,np.eye(3),atol=1.e-4):return None
    w/=vol6
    center=w@sums/4
    cov=(np.einsum('t,tki,tkj->ij',w,v,v)+np.einsum('t,ti,tj->ij',w,sums,sums))/20-np.outer(center,center)
    if np.linalg.eigvalsh(cov).min()< -1.e-6 or np.trace(cov)<=0:return None
    # tr(inertia) / mass = 2*tr(covariance) for a valid solid, no axis rotation.
    cuts=center[:,None]+np.sqrt(2*np.trace(cov))*CUTS
    cdf=np.empty((3,len(CUTS)))
    for k in range(3):
        mask=normals[:,k]!=0
        cdf[k]=_cdf(v[mask,:,k],normals[mask,k]*3/vol6,cuts[k])
    mass=np.diff(cdf,axis=1,prepend=0.,append=1.)
    if not np.isfinite(mass).all() or mass.min()< -1.e-4:return None
    mass=np.maximum(mass,0.)
    return mass/mass.sum(1,keepdims=True)

"""Estimate log inertia-normalized volume from eight views, without query geometry."""
import numpy as np


def log_volume(geo):
    # g[4:7]^2 = 12 * eigenvalues(covariance) / longest_side^2.
    # tr(inertia)/mass = 2 * tr(covariance). Divide volume by that scale cubed.
    g=np.asarray(geo,dtype=float)
    assert g.ndim==2 and g.shape[1]==7
    volume=g[:,0]*g[:,1]*g[:,2]
    scale2=np.square(g[:,4:]).sum(axis=1)/6
    ok=np.isfinite(g).all(1)&(g[:,:3]>0).all(1)&(scale2>0)
    out=np.full(len(g),np.nan)
    out[ok]=np.log(volume[ok])-1.5*np.log(scale2[ok])
    return out


def compare(z,geo):
    # Soft cue only. The score also tests poses without inertia normalization.
    other=log_volume(geo)
    assert np.shape(z)==other.shape
    return np.exp(-np.abs(z-other))[:,None]


def _views(desc):
    """Projected spread and occupied area, silhouette complexity, shading and edges."""
    m,v,e=desc.reshape(-1,3,8,32,32).astype('float32').transpose(1,0,2,3,4)/255.
    line=(np.arange(32,dtype='float32')-15.5)/16
    x,y=np.meshgrid(line,line)
    area=m.sum((2,3)).clip(.001)
    def avg(a):return a.sum((2,3))/area
    cx,cy=avg(m*x),avg(m*y)
    xx,yy,xy=avg(m*x*x)-cx**2,avg(m*y*y)-cy**2,avg(m*x*y)-cx*cy
    det=np.maximum(xx*yy-xy**2,1.e-8)
    box=(m.max(2)>.4).sum(2)*(m.max(3)>.4).sum(2)
    border=sum(np.abs(np.diff(m,axis=k)).sum((2,3)) for k in (2,3))
    values=[area/1024,area/np.maximum(box,1),cx,cy,xx,yy,xy,xx+yy,
            area/1024/np.sqrt(det),det/(xx+yy).clip(.001)**2,
            border/area,border**2/area,avg(m*m),avg(e),avg(e*m),avg(e*e),
            avg(v),avg(v*v),avg(m*v),avg(v*e),avg(e*(x*x+y*y)),avg(v*(x*x+y*y))]
    for t in (.3,.5,.6,.65,.7,.8):values.append(avg(m*(v>t)))
    u=np.stack(values,axis=2)
    return np.concatenate([u.mean(1),u.std(1),u.min(1),u.max(1)],axis=1).astype(float)


def _features(desc):
    assert desc.dtype==np.uint8 and desc.shape[1:]==(3,8192)
    return np.concatenate([_views(desc[i:i+256]) for i in range(0,len(desc),256)])


def _design(x,m):
    q=np.clip((x-m['mu'])/m['std'],-4,4)
    return np.concatenate([q,np.tanh(q@m['W']+m['bias'])],axis=1)


def fit(desc,geo,ids):
    """ids indexes the auxiliary subset only, disjoint from all reranking queries."""
    ids=np.asarray(ids)
    assert ids.ndim==1 and ids.dtype.kind in 'iu' and len(np.unique(ids))==len(ids)
    assert len(desc)==len(geo) and np.all((0<=ids)&(ids<len(desc)))
    labels=log_volume(geo[ids])
    ok=np.isfinite(labels)
    assert ok.any()
    x=_features(desc)
    a,b=x[ids[ok]],labels[ok]
    rng=np.random.default_rng(42)
    m=dict(mu=a.mean(0),std=a.std(0).clip(1.e-6),avg=b.mean(),n_fit=len(b),
           W=rng.normal(0,1/np.sqrt(a.shape[1]),(a.shape[1],768)),bias=rng.uniform(-.9,.9,768))
    z=_design(a,m)
    m['coef']=np.linalg.solve(z.T@z+12*np.eye(z.shape[1]),z.T@(b-m['avg']))
    return _design(x,m)@m['coef']+m['avg'],m


def predict(desc,model):
    return _design(_features(desc),model)@model['coef']+model['avg']

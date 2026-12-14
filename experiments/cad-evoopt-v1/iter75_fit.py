"""Refit all views subject to circular cross-sections of the proposed part."""
import numpy as np
from iter68_stretch import FIT,spans,accept,measure


def axial(cyl):
    ids=set()
    for c in cyl:
        axis=np.abs(c['axis'])
        i=int(axis.argmax())
        if np.linalg.norm(axis-np.eye(3)[i])>1.e-7:return None
        ids.add(i)
    return ids.pop() if len(ids)==1 else None


def constrained(jac,target,peer,axis):
    # The radial x and y changes for a z cylinder share one coefficient.
    free=np.eye(3)[:,axis]
    p=np.column_stack((1-free,free))
    a=jac[FIT].reshape(-1,3)@p
    y=(target-peer)[FIT].ravel()
    if np.mean(y*y)<1:return
    penalty=p.T@(np.eye(3)-1/3)@p*9*len(y)
    w=np.ones(len(y))
    for _ in range(3):
        b=a.T*w
        dx=np.linalg.solve(b@a+penalty,b@y)
        w=1/np.maximum(1,np.abs(y-a@dx)/3)
    x=1+p@dx
    if x.min()>=.70 and x.max()<=1.30 and x.max()/x.min()>=1.015:return x


def refit(pts,target,peer,axes):
    axis=axial(axes)
    if axis is None:return 'multi_or_oblique',None,None
    j=spans(pts)
    x=constrained(j,target,peer,axis)
    if x is None:return 'range',None,None
    if not accept(j,spans(pts*x),target,peer):return 'views',None,None
    v=measure(pts*x)
    if v is None:return 'grid',None,None
    return 'fit',x,v


def check():
    from test_iter32_grid import block
    p=block([-6,-3,-1.5],[6,3,1.5])
    j=spans(p)
    v=j.sum(-1)
    axes=[dict(axis=x) for x in np.eye(3)]
    assert axial(axes[:2]) is None and axial([dict(axis=[.6,.8,0])]) is None
    for n in range(3):
        assert axial([axes[n],dict(axis=-np.eye(3)[n])])==n
        s=np.full(3,.93)
        s[n]=1.18
        t=spans(p*s).sum(-1)
        state,x,grid=refit(p,t,v,[axes[n]])
        assert state=='fit' and abs(x-s).max()<.015 and np.ptp(np.delete(x,n))==0
        assert constrained(j,v,v,n) is None
        assert constrained(j,2*v,v,n) is None
        assert refit(p,t,v,axes)[0]=='multi_or_oblique'
        t[[0,7]]=v[[0,7]]
        assert refit(p,t,v,[axes[n]])[0]=='views'

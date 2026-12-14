"""IoU-gap-weighted pairwise logistic ranking on the existing iter5_rank.basis."""
import numpy as np


# For triples sum_ij (z_i-z_j)(z_i-z_j)' = 3 sum_i (z_i-mean)(z_i-mean)'.
# At zero, logistic curvature is 1/4. Match the old within-query ridge scale.
REG=30./4


def pairs(z,y):
    z,y=np.asarray(z,float),np.asarray(y,float)
    assert z.ndim==3 and z.shape[:2]==y.shape and z.shape[1]==3 and len(y)
    assert np.isfinite(z).all() and np.isfinite(y).all()
    i,j=np.triu_indices(3,1)
    gap=y[:,i]-y[:,j]
    w=np.abs(gap).ravel()
    if w.sum()>0:w/=w.mean()
    a=(z[:,i]-z[:,j])*np.sign(gap)[:,:,None]
    return np.ascontiguousarray(a.reshape(len(w),-1)),w


def loss_grad(a,w,beta):
    margin=a@beta
    p=np.exp(-np.logaddexp(0.,margin))
    loss=w@np.logaddexp(0.,-margin)+.5*REG*(beta@beta)
    return loss,REG*beta-a.T@(w*p),w*p*(1-p)


def fit(z,y,*,uniform=False):
    """Pass already transformed (N,3,D) features. Return replacement coef and fit diagnostics."""
    a,w=pairs(z,y)
    if uniform and w.any():
        w=(w>0)/np.mean(w>0)
    beta=np.zeros(a.shape[1])
    loss,grad,curvature=loss_grad(a,w,beta)
    initial=loss
    norm=max(1.,np.max(np.abs(grad)))
    n=0
    while n<40 and np.max(np.abs(grad))>1.e-8*norm:
        q=a*np.sqrt(curvature)[:,None]
        h=q.T@q
        del q
        h.flat[::len(beta)+1]+=REG
        step=np.linalg.solve(h,grad)
        slope=grad@step
        for k in range(30):
            t=.5**k
            proposal=beta-t*step
            value,g,c=loss_grad(a,w,proposal)
            if value<=loss-1.e-4*t*slope:
                beta,loss,grad,curvature=proposal,value,g,c
                break
        else:break
        n+=1
    rel=float(np.max(np.abs(grad))/norm)
    info=dict(converged=rel<=1.e-8,iterations=n,objective=float(loss),initial=float(initial),
        relative_grad=rel,n_pairs=len(w),n_ties=int((w==0).sum()),reg=REG)
    return beta[:,None],info

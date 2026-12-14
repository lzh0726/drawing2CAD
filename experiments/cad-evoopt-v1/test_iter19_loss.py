"""Synthetic checks for the pairwise replacement of the existing ranker coefficients."""
import json
import numpy as np
from iter19_loss import REG,fit,loss_grad,pairs


def test_pairs():
    z=np.array([[[2.],[7.],[1.]]])
    a,w=pairs(z,[[.1,.8,.3]])
    assert np.array_equal(a[:,0],[5,-1,6])
    assert np.allclose(w,[1.5,3/7,15/14])
    centered=z[0]-z[0].mean(0)
    assert np.allclose(a.T@a,3*centered.T@centered)
    _,w=pairs(z,[[.2,.8,.2]])
    assert np.allclose(w,[1.5,0,1.5])
    u,_=fit(z,[[.1,.8,.3]],uniform=True)
    v,_=fit(z,[[.2,.9,.8]],uniform=True)
    assert np.allclose(u,v)
    coef,report=fit(z,[[.3,.3,.3]])
    assert not coef.any() and report['converged'] and report['iterations']==0
    assert report['objective']==0 and report['n_ties']==3


def test_gradients():
    rng=np.random.default_rng(3)
    a,w=pairs(rng.normal(size=(9,3,5)),rng.random((9,3)))
    b=rng.normal(size=5)
    value,g,c=loss_grad(a,w,b)
    h=a.T@(c[:,None]*a)+REG*np.eye(5)
    assert np.allclose(value,sum(w*np.log1p(np.exp(-a@b)))+.5*REG*(b@b))
    for j,d in enumerate(np.eye(5)*1.e-5):
        hi,gh,_=loss_grad(a,w,b+d)
        lo,gl,_=loss_grad(a,w,b-d)
        assert np.isclose((hi-lo)/2.e-5,g[j],rtol=1.e-7,atol=1.e-7)
        assert np.allclose((gh-gl)/2.e-5,h[:,j],rtol=1.e-7,atol=1.e-7)
    assert all(np.isfinite(v).all() for v in loss_grad(a,w,1.e5*b))


def test_fit():
    rng=np.random.default_rng(42)
    z=rng.normal(size=(240,3,7))
    y=1/(1+np.exp(-(z@np.arange(7)/5)))
    coef,info=fit(z,y)
    json.dumps(info,allow_nan=False)
    assert coef.shape==(7,1) and info['converged'] and info['n_pairs']==720
    assert info['objective']<info['initial'] and np.isclose(info['initial'],720*np.log(2))
    assert ((z@coef)[:,:,0].argmax(1)==y.argmax(1)).mean()>.95
    perm=np.argsort(rng.random(y.shape),axis=1)
    idx=np.arange(len(y))[:,None],perm
    other,check=fit(z[idx]+rng.normal(size=(len(y),1,7)),y[idx]*.9)
    assert check['converged'] and np.allclose(other,coef)
    reversed_coef,_=fit(z,1-y)
    assert np.allclose(reversed_coef,-coef)


if __name__=='__main__':
    test_pairs()
    test_gradients()
    test_fit()
    print('Pair weights, ties, gradient, curvature, convergence and order invariance passed')

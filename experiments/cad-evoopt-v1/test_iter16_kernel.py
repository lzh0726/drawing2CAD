"""Synthetic checks for the auxiliary volume model, without reading real labels or writing state."""
from unittest.mock import patch
import numpy as np
import iter16_kernel as k


def test_kernel():
    rng=np.random.default_rng(42)
    desc=rng.integers(0,255,(42,3,8192),dtype='uint8')
    geom=rng.uniform(.2,1.,size=(42,7))
    ids=np.arange(34)
    _,params=k.volume.fit(desc,geom,ids)
    x=k.design(desc,params)
    K=k.kernel(x,x)
    assert np.max(abs(K-K.T))<1.e-4 and np.linalg.eigvalsh(K).min()>-1.e-4
    with patch.object(k,'state'):
        a=k.solve(x,ids,geom)
        geom[34:]=np.nan
        b=k.solve(x,ids,geom)
    assert np.allclose(a['alpha'],b['alpha'])
    query=k.block(x,np.arange(34,42))
    bank=k.block(x,ids)
    pred=k.forecast(query,bank,b)
    assert np.isfinite(pred).all() and np.allclose(pred,k.forecast(x,bank,a)[34:])
    print('Symmetry, eigenvalues, exclusion and batch replay passed')


if __name__=='__main__':test_kernel()

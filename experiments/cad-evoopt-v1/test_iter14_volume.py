"""Analytic inertia checks, hidden-label isolation and external inference replay."""
from io import BytesIO
import numpy as np
from iter14_volume import log_volume,compare,fit,predict


def test_normalization():
    # Uniform box tr(I)/mass=(a²+b²+c²)/6. Sphere tr(I)/mass=6r²/5.
    r=np.sqrt(.6)
    geo=np.array([[1,1,1,1/3,1,1,1],[1,.1,1,5/6,.1,1,1],
                  [np.pi/6,1,1,1/3,r,r,r]])
    vol=np.array([1/.5**1.5,.1/(2.01/6)**1.5,(4*np.pi/3)/(6/5)**1.5])
    assert np.allclose(log_volume(geo),np.log(vol))
    cue=compare(np.full(3,np.log(vol[0])),geo)
    assert cue.shape==(3,1)
    assert np.allclose(cue[:,0],np.minimum(vol,vol[0])/np.maximum(vol,vol[0]))
    geo[0]=np.nan
    assert np.isnan(compare(np.zeros(3),geo)[0,0])


def test_isolation():
    rng=np.random.default_rng(1)
    x=rng.integers(0,256,(260,3,8192),dtype=np.uint8)
    g=rng.uniform(.05,.95,(len(x),7))
    ids=np.arange(0,len(g),2)
    g[2]=np.nan
    z,m=fit(x,g,ids)
    assert m['n_fit']==len(ids)-1 and z.shape==(len(g),) and np.isfinite(z).all()
    g[1::2]=np.nan
    z2,m2=fit(x,g,ids)
    assert np.allclose(z,z2) and all(np.array_equal(m[k],m2[k]) for k in m)
    f=BytesIO()
    np.savez(f,**m)
    f.seek(0)
    with np.load(f,allow_pickle=False) as saved:
        assert np.allclose(predict(x[1::2],saved),z[1::2])
        assert np.allclose(predict(x[-1:],saved),z[-1:])


if __name__=='__main__':
    test_normalization()
    test_isolation()
    print('Volume normalization, held label isolation and NPZ inference passed')

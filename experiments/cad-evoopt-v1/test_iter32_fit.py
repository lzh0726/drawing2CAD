"""Synthetic input / predictor / reranking contract. No experiment artifact writes."""
from unittest.mock import patch
import numpy as np
import torch
import iter32_fit as t
from iter32_lift import check


def smoke():
    check()
    torch.set_num_threads(8)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    img=torch.randint(0,256,(40,3,8192),dtype=torch.uint8)
    grids=np.zeros((40,32,32,32),dtype=np.uint8)
    grids[:,5:20,8:14,1:10]=255
    with patch.object(t,'EPOCHS',1),patch.object(t,'state'):
        net,curve=t.fit(img,grids,np.arange(24))
        assert np.isfinite(curve).all()
        s=t.estimate(net,img,np.arange(24,37),grids)
        assert s.shape==(13,2,1)
        rng=np.random.default_rng(0)
        q=rng.integers(0,40,size=(13,4))
        q[:,0]=np.arange(24,37)
        x=t.estimate(net,img,q[:,0],grids,q)
        assert x.shape==(13,2,3) and np.allclose(x,s)


def test_blend():
    rng=np.random.default_rng(42)
    b=rng.random((10192,3))
    p=rng.random((10192,2,3))
    y=b[:8192]*.75+.25*p[:8192,0,:]
    a=np.ones(10192,bool)
    a[-3:]=False
    w,c=t.blend(b,p,y,np.ones(8192,bool),a)
    assert abs(w-.25)<1.e-9 and all(len(v)==2000 for v in c.values())
    assert c['kernel'][-3:]==c['ordered'][-3:]==c['shuffled'][-3:]
    # The withheld images may affect their predictions but never the fitted weight.
    p[8192:]=0.
    assert t.blend(b,p,y,np.ones(8192,bool),a)[0]==w


if __name__=='__main__':
    smoke()
    test_blend()
    print('synthetic fit and choice tests passed')

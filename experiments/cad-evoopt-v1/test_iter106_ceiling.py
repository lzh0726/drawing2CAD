"""Synthetic only. No model, experiment data or network."""
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import iter106_ceiling as c


def test_bounds():
    idx,keep=c.split()
    assert (len(idx),len(keep))==(512,1328)
    assert np.array_equal(np.sort(np.r_[idx,keep]),np.arange(1840))
    v=np.zeros((2,24))
    v[:,:6]=[.7,.6,.3,.9,.5,.8]
    occ=np.zeros((2,24,2))
    occ[:,3:5]=.01
    occ[:,5]=[.01,.001]
    valid=np.ones_like(v,bool)
    valid[1,0]=False
    p=np.array([[0,3,3,0],[0,3,0,0]])
    eligible,strict=c.masks(v,occ,valid,p)
    assert np.array_equal(np.nonzero(eligible[0])[0],[0,3,4])
    assert np.array_equal(np.nonzero(strict[0])[0],[0,3]) and strict[1].sum()==1
    y=np.zeros_like(v)
    y[:,:6]=[.5,.9,.1,.3,.7,.8]
    r=c.diagnostic(v,y,p,eligible,strict,lambda a,b:float((b-a).mean()))
    assert np.allclose(list(r['headroom'].values()),[.1,.1,.2,.1])
    assert r['guard_switches']['large']['severe']==1
    assert np.isclose(r['calibration']['4-8']['gain']['overestimate'],.4)


def test_resume():
    q=np.arange(64)
    ids=q[:,None]*24+100+np.arange(24)
    known=np.zeros((64,24,2))
    known[:,3:]=np.nan
    resource=SimpleNamespace(RUSAGE_SELF=0,getrusage=lambda _:SimpleNamespace(ru_maxrss=1024))
    def score(j,i):
        assert j in ids[i,3:]
        return dict(scores=[.1,.6],odd_max=2)
    proxy=SimpleNamespace(geom=int,poses=score)
    def pin(path,d):
        if d['start']==32:raise InterruptedError()
        c.publish(path,d)
    def loader(items,idx):return {j:j for j in idx}
    with TemporaryDirectory() as root,patch.multiple(c,OUT=Path(root),SIZE=64,state=lambda *a,**k:None),\
         patch.dict(sys.modules,resource=resource),patch.object(c,'blobs',side_effect=loader) as load:
        try:c.measure(None,q,ids,known.copy(),'lock',proxy,pin)
        except InterruptedError:pass
        assert c.measure(None,q,ids,known,'lock',proxy,c.publish)==64*21
        remaining=load.call_args.args[1]
        assert len(remaining)==32*22 and not set(q[:32]).intersection(remaining)
        assert np.all(known[:,:3]==0) and np.all(known[:,3:]==[.6,2])


if __name__=='__main__':
    test_bounds()
    test_resume()
    print('Split, masks, gain attribution, calibration and resume passed.')

"""Fit scales in native object coordinates, with an optional four-fold support refit."""
import numpy as np
from iter83_stability import MAP,BACK,rotation,stretch
from iter78_step import variant
from iter79_large import active

PAIRS=((0,7),(1,4),(2,5),(3,6))


def leave_out(i):
    a,b=PAIRS[i]
    return [a,*[j for j in range(8) if j not in (a,b)],b]


def symmetric(p,j,target,w):
    # Each of the four independent projection axes serves once as an unseen check.
    hits=0
    for i in range(4):
        ix=leave_out(i)
        x=stretch.fit(j[ix],target[ix],w[ix])
        if x is not None and stretch.accept(j[ix],stretch.spans(p*x)[ix],target[ix],w[ix]):hits+=1
        if hits<i: return
    # Fit all calipers and recompute active support vertices at each step.
    y=(target-w).ravel()
    x=np.ones(3)
    for step in range(3):
        a=(j if not step else stretch.spans(p*x)/x).reshape(-1,3)
        weights=1/np.maximum(1,np.abs(y-a@(x-1))/3)
        b=a.T*weights
        x=1+np.linalg.solve(b@a+(np.eye(3)-1/3)*9*len(y),b@y)
        if x.min()<.70 or x.max()>1.30:return
    if x.max()/x.min()<1.015:return
    error=abs(target-w)
    left=abs(target-w-(stretch.spans(p*x)-j).sum(-1))
    if sum(left[[a,b]].mean()<.90*error[[a,b]].mean() for a,b in PAIRS)>=3:return x


def fit(p,w,observed,k):
    # 'observed' is the target measurement in camera order, p and w are native.
    r=rotation(k)
    rotated=p@r.T
    peer=w.ravel()[MAP[k]]
    new=stretch.spans(rotated)
    old=stretch.fit(new,observed,peer)
    if old is not None:
        old=abs(r).T@old if stretch.accept(new,stretch.spans(rotated*old),observed,peer) else None
    target=observed.ravel()[BACK[k]]
    j=stretch.spans(p)
    x=stretch.fit(j,target,w)
    if x is not None and not stretch.accept(j,stretch.spans(p*x),target,w):x=None
    return old,x,symmetric(p,j,target,w)


def proposal(p,grid,c,d,x,forecasts):
    if x is None:return 'views',None
    dims=variant(c,d,x,1.)
    if not active(dict(variants=[dims])):return 'small',None
    trial=stretch.measure(p*x)
    if trial is None:return 'grid',None
    if np.array_equal(trial,grid):return 'same',None
    from iter66_voted import s
    pair=np.stack([grid,trial])[None].astype(float)/255
    for z in forecasts:
        before,after=s.train.agreement(z[None],pair)[0]
        if after-before<=.002:return 'vote',None
    return 'use',dims


def check():
    from test_iter32_grid import block
    p=block([-60.,-35.,-14.],[60.,35.,14.])
    w=stretch.spans(p).sum(-1)
    scale=np.array([1.02,1.18,.86])
    t=stretch.spans(p*scale).sum(-1)
    for k in range(24):
        current=fit(p,w,t.ravel()[MAP[k]],k)
        assert all(x is not None and max(abs(x-scale))<.015 for x in current)
        if not k:ref=current
        for a,b in zip(current[1:],ref[1:]):assert np.array_equal(a,b)
    assert all(x is None for x in fit(p,w,w,0))
    partial=w.copy()
    partial[[0,7]]=t[[0,7]]
    assert fit(p,w,partial,0)[2] is None

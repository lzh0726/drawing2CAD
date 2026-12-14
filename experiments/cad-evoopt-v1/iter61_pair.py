"""Condition two fractional errors on the proposed solid and its eight-view residual."""
import numpy as np
import torch
from torch import nn
from torch.nn.functional import softplus
from iter32_lift import lift
from iter32_net import Network,block
from iter45_screen import edit,connected
from iter46_exact import _search


def model():
    m=Network()
    m.fuse=block(49,8,1)
    m.head[-1]=nn.Conv3d(4,2,1)
    with torch.no_grad():
        m.head[-1].bias.copy_(torch.tensor([-1.7,-4.]))
    return m


def inputs(images,other,a,control='real'):
    x=lift(images,permuted=control=='wrong_camera')
    delta=torch.zeros_like(x) if control=='no_difference' else x-lift(other)
    return torch.cat([x,delta,a[:,None]],dim=1)


def objective(z,a,target):
    drop,add=z.unbind(1)
    excess=a*softplus(drop)-(a-target).relu()*drop
    missing=(1-a)*softplus(add)-(target-a).relu()*add
    return ((excess+missing).flatten(1).sum(1)/a.flatten(1).sum(1).clamp_min(1.)).mean()


def proposals(args):
    a,drop,add=args
    if not connected(a>0):return []
    initial=a.sum()
    keep=a*(1-drop)
    expected=keep.sum()+((1-a)*add).sum()
    accepted=[]
    for _ in range(3):
        shared=keep*(a>0)
        c=shared.sum()
        u=a.sum()+expected-c
        axis,t,l,b,r=_search(a,shared,float(a.sum()),float(c),float(u))
        if axis<0:break
        lo,hi=[t,l],[b,r]
        lo.insert(axis,0)
        hi.insert(axis,32)
        box=list(map(int,lo+hi))
        new=edit(a,box)
        common=shared[new>0].sum()
        if common/(new.sum()+expected-common)<=c/u+.002:break
        if new.sum()<initial*.6999999 or not connected(new>0):break
        accepted.append(box)
        a=new
    return accepted


def apply(a,boxes):
    for box in boxes:a=edit(a,box)
    return a


def check():
    # At half occupancy the conditional intersection can be 1/4, not 1/2.
    a=torch.full((2,1),.5)
    q=torch.tensor([[0.],[1.]])
    logits=torch.zeros((1,2,1),requires_grad=True)
    objective(logits.expand(2,-1,-1),a,q).backward()
    torch.testing.assert_close(logits.grad,torch.zeros_like(logits))
    assert torch.minimum(a,q).mean()==.25 and torch.minimum(a.mean(),q.mean())==.5
    grid=np.zeros((32,)*3)
    grid[4:28,4:28,6:16]=.75
    hole=edit(grid,[8,8,0,14,13,32])
    target=edit(hole,[19,18,0,24,23,32])
    zero=np.zeros_like(grid)
    assert proposals((grid,zero,zero))==[]
    steps=proposals((grid,(grid>target).astype(float),zero))
    assert len(steps)==2 and np.array_equal(apply(grid,steps),target)
    split=edit(grid,[14,0,0,17,32,32])
    assert proposals((grid,(grid>split).astype(float),zero))==[]
    x=torch.zeros((2,3,8192),dtype=torch.uint8)
    g=torch.from_numpy(np.stack([grid,hole])).float()
    m=model()
    z=m(inputs(x,x,g))
    assert z.shape==(2,2,32,32,32)
    loss=objective(z,g,g.flip(0))
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in m.parameters())

"""CPU synthetic checks only. No CAD files or saved tensors."""
import torch
from iter32_net import Network,loss


def test_fractional_loss():
    y=torch.zeros(4,32,32,32)
    y[1]=1
    y[2,12,5:23,8:25]=1
    y[3,8:22,10:22,13]=.25
    logits=torch.zeros_like(y,requires_grad=True)
    value=loss(logits,y)
    separate=torch.stack([loss(z[None],t[None]) for z,t in zip(logits,y)])
    torch.testing.assert_close(value,separate.mean())
    value.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[2,12,6,10]<0 and logits.grad[2,12,6,7]>0
    assert loss((y-.5)*240,y).isfinite()
    exact=torch.logit(y.clamp(.00001,.99999))
    assert loss(exact,y)<loss(exact.neg(),y)
    rounded=exact.clone()
    rounded[y==.25]=6
    assert loss(exact,y)<loss(rounded,y)


def test_network():
    torch.manual_seed(42)
    m=Network()
    assert sum(p.numel() for p in m.parameters())==6045
    z=torch.rand(12,24,32,32,32)
    with torch.no_grad():
        logits=m.eval()(z)
        assert logits.shape==(12,32,32,32) and logits.dtype==torch.float32
        torch.testing.assert_close(m(z[:1]),logits[:1],atol=1.e-5,rtol=1.e-5)
        torch.manual_seed(42)
        torch.testing.assert_close(Network().eval()(z[:1]),logits[:1],atol=1.e-5,rtol=1.e-5)
    y=torch.zeros_like(logits)
    y[:,6:26,6:26,15:17]=1
    y[:,12:19,12:19,:]=0
    y[:,6:26,6:26,17]=.25
    value=loss(m.train()(z),y)
    value.backward()
    assert value.isfinite() and all(torch.isfinite(p.grad).all() for p in m.parameters())
    assert m.fuse[0].weight.grad.abs().sum()>0


def check():
    test_fractional_loss()
    test_network()
    print('occupancy CPU checks passed')


if __name__=='__main__':
    torch.set_num_threads(6)
    check()

"""Cell-aligned image residuals for an immutable occupancy predictor."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from no_retrieval_fit64 import cameras,rotate,GRID
from no_retrieval_data64 import STEP,SCREEN

ARMS=('shape','coarse','aligned','detail')


def projection():
    a=(np.arange(64)-31.5)*STEP
    xyz=np.stack(np.meshgrid(a,a,a,indexing='ij'),-1)
    return torch.from_numpy((np.einsum('xyzi,aki->axyzk',xyz,SCREEN)/128.).astype('float32')).reshape(8,64,4096,2)


def lift(pixels,grid,b):
    n=grid.shape[1]
    v=F.grid_sample(pixels.float(),grid.repeat(b,1,1,1),align_corners=False)
    v=v.reshape(b,-1,n,n,n)
    if n==32:v=F.interpolate(v,scale_factor=2,mode='nearest')
    return v


class Refine(nn.Module):
    def __init__(self,arm):
        super().__init__()
        assert arm in ARMS
        self.arm=arm
        self.register_buffer('grid',GRID if arm=='coarse' else projection(),persistent=False)
        self.encoder=nn.Sequential(nn.Conv2d(3,12,3,padding=1),nn.SiLU(),
             nn.Conv2d(12,12,3,padding=1),nn.SiLU(),nn.Conv2d(12,2,1))
        self.body=nn.Sequential(nn.Conv3d(43,16,1),nn.SiLU(),
            nn.Conv3d(16,12,3,padding=1),nn.SiLU(),nn.Conv3d(12,8,3,padding=1),nn.SiLU(),nn.Conv3d(8,1,1))
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self,z,views):
        b=len(z)
        v=z.float()[:,None]
        p=v.sigmoid()
        c=F.avg_pool3d(p,3,1,1)
        if self.arm=='shape':
            f=p.new_zeros((b,40,64,64,64))
        else:
            side=128 if self.arm=='detail' else 64
            x=views.transpose(1,2).reshape(b*8,3,side,side).float()/255.
            f=lift(torch.cat([x,self.encoder(x).float()],1),self.grid,b)
        x=torch.cat([p,c,v.clamp(-10,10)*.1,f],1).contiguous(memory_format=torch.channels_last_3d)
        return z.float()+4.*torch.tanh(self.body(x)[:,0].float()*.25)


@torch.inference_mode()
def predict(prior,net,lo,hi,device,bs=6):
    assert not prior.training and not net.training
    field=[]
    for j in range(0,len(lo),bs):
        x=lo[j:j+bs].to(device)
        y=hi[j:j+bs].to(device) if net.arm=='detail' else x
        pred=[]
        for k in range(4):
            z=prior(cameras(x,k))
            pred.append(rotate(net(z,cameras(y,k)).sigmoid(),k,True))
        field.append((sum(pred)/4.).cpu())
    return torch.cat(field)


def tests():
    torch.manual_seed(101)
    torch.set_num_threads(3)
    g=projection().reshape(8,64,64,64,2)
    parent=g.reshape(8,32,2,32,2,32,2,2).mean((2,4,6))
    torch.testing.assert_close(parent,GRID.reshape(8,32,32,32,2),atol=1.e-6,rtol=0)
    for n in (64,128):
        span=(torch.arange(n)+.5)*2./n-1
        xy=torch.stack(torch.meshgrid(span,span,indexing='ij')[::-1])[None].repeat(8,1,1,1)
        a=lift(xy,projection(),1).reshape(8,2,64,64,64).permute(0,2,3,4,1)
        inside=g.abs().amax(-1)<.96
        torch.testing.assert_close(a[inside],g[inside],atol=1.e-6,rtol=0)
    x=torch.randint(255,(1,3,8,128,128),dtype=torch.uint8)
    z=torch.randn(1,64,64,64)
    for arm in ARMS:
        net=Refine(arm)
        im=x if arm=='detail' else x[:,:,:,::2,::2]
        torch.testing.assert_close(net(z,im),z,atol=0,rtol=0)
        net.body[-1].weight.data.fill_(.01)
        y=net(z,im)
        y.sigmoid().mean().backward()
        assert torch.isfinite(y).all() and (y-z).abs().max()<=4.001
        assert net.body[0].weight.grad.abs().sum()>0
        if arm!='shape':assert net.encoder[0].weight.grad.abs().sum()>0
    print('Projection, 64/128 sampling centers, identity, bounded update, backward: OK')


if __name__=='__main__':
    assert __debug__
    tests()

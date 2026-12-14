"""Image-only reconstruction with an optional CT-free first-surface cue.
Signed depth bins increase towards the camera. The model never sees a reference at inference.
"""
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from safetensors.torch import load_file
from no_retrieval_fit64 import Fine,GRID,W,field,cameras,rotate
from no_retrieval_data64 import STEP
from no_retrieval_depth_data import FORWARD,RANGE
from iter44_loss import partial

MODES=('context','depth_loss','visibility')


def grid3():
    q=(np.arange(32)-15.5)*(2*STEP)
    cells=np.stack(np.meshgrid(q,q,q,indexing='ij'),-1)
    depth=np.clip(np.einsum('ai,xyzi->axyz',FORWARD,cells)/RANGE,-63/64,63/64)
    return torch.cat([GRID.reshape(8,32,32,32,2),torch.from_numpy(depth).float()[...,None]],-1)


def conv(c,k,s=1):
    return nn.Sequential(nn.Conv2d(c,k,3,stride=s,padding=1,bias=False),nn.BatchNorm2d(k),nn.SiLU())


class Surface(nn.Module):
    def __init__(self):
        super().__init__()
        self.level0=nn.Sequential(conv(5,24),conv(24,24))
        self.level1=nn.Sequential(conv(24,32,2),conv(32,32))
        self.level2=nn.Sequential(conv(32,48,2),conv(48,48),conv(48,48,2),conv(48,48),conv(48,32))
        self.middle=nn.Sequential(conv(64,40),conv(40,24))
        self.merge=nn.Sequential(conv(48,32),conv(32,24))
        self.texture=nn.Conv2d(24,8,1)
        self.surface=nn.Conv2d(24,65,1)
        t=(torch.arange(64)-31.5)/32
        self.register_buffer('uv',torch.stack(torch.meshgrid(t,t,indexing='ij'))[None],persistent=False)

    def forward(self,x):
        def join(a,b):
            return torch.cat((a,F.interpolate(b,size=a.shape[2:],mode='bilinear',align_corners=False)),1)
        a=self.level0(torch.cat((x,self.uv.expand(len(x),-1,-1,-1)),1))
        b=self.level1(a)
        c=self.middle(join(b,self.level2(b)))
        h=self.merge(join(a,c))
        return self.texture(h).float(),self.surface(h).float()


def unproject(p,coords):
    # Cumulative mass before the query along the outward direction (background is empty).
    # Signed gap is estimated from the full distribution, with a +/- one-bin surface band.
    cdf=p.cumsum(1)
    clear=(cdf[:,1:]+cdf[:,:-1])*.5
    shell=F.avg_pool3d(p[:,None,1:],(3,1,1),stride=1,padding=(1,0,0)).squeeze(1)*3.
    scores=F.grid_sample(torch.stack((clear,shell),1),coords,align_corners=False)
    return scores


class DepthNet(nn.Module):
    def __init__(self,mode):
        super().__init__()
        assert mode in MODES
        self.mode=mode
        self.core=Fine()
        self.views=Surface()
        self.join=nn.Conv3d(64,32,1,bias=False)
        nn.init.zeros_(self.join.weight)
        self.register_buffer('coordinates',grid3(),persistent=False)

    def forward(self,x,aux=False):
        b=len(x)
        c=self.core
        v=x.transpose(1,2).reshape(-1,3,64,64).float()/255.
        texture,logits=self.views(v)
        grid=c.screen.repeat(b,1,1,1)
        def back(a):
            return F.grid_sample(a,grid,align_corners=False).reshape(b,-1,32,32,32).contiguous(memory_format=torch.channels_last_3d)
        lifted=back(torch.cat([v,c.conv(v).float()],1))
        if self.mode=='visibility':
            cues=unproject(logits.softmax(1),self.coordinates.repeat(b,1,1,1,1))
            # Visibility is a learned cue. Occlusion never forces a voxel to be filled.
            tex=back(texture[:,:6])
            features=torch.cat([tex,cues.reshape(b,16,32,32,32)],1).contiguous(memory_format=torch.channels_last_3d)
        else:
            features=back(texture)
        stem=c.early[0]
        h=stem[0](lifted)+self.join(features)
        a=c.early[1](stem[2](stem[1](h)))
        mid=c.coarse(a)
        up=c.up(mid+F.interpolate(c.deep(mid),scale_factor=2,mode='trilinear',align_corners=False))
        fused=torch.cat([a,F.interpolate(up,scale_factor=2,mode='trilinear',align_corners=False)],dim=1)
        z=c.finish(fused).float().reshape(b,2,2,2,32,32,32)
        z=z.permute(0,4,1,5,2,6,3).reshape(b,64,64,64)
        return (z,logits) if aux else z


def objective(mode,z,t,logits,depth):
    loss=partial(z.float(),t)
    if mode=='context':return loss,loss.detach()*0
    y=depth.reshape(-1,64,64).long()
    cost=F.cross_entropy(logits,y,reduction='none')
    hit=(y!=0)
    ce=(cost*hit).sum()/hit.sum().clamp_min(1)+.15*(cost*~hit).sum()/(~hit).sum().clamp_min(1)
    return loss+.06*ce,ce.detach()


def smoke():
    torch.set_num_threads(4)
    torch.manual_seed(442)
    # Signed order must put +Z-oriented camera-facing locations nearer than a central plane.
    coords=grid3()
    p=torch.zeros((8,65,64,64))
    p[:,33]=1.
    p.requires_grad_()
    values=unproject(p,coords)
    inview=(coords[...,:2].abs()<.93).all(-1)
    assert values[:,0][inview&(coords[...,2]>.09)].min()>.999
    assert values[:,0][inview&(coords[...,2]<-.09)].max()<.001
    center=inview&(coords[...,2].abs()<.014)
    assert center.any() and values[:,1][center].min()>.99
    values.mean().backward()
    assert torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
    x=torch.randint(256,(2,3,8,64,64),dtype=torch.uint8)
    target=torch.zeros((2,64,64,64))
    target[:,15:35,16:44,11:25]=1.
    depth=torch.randint(65,(2,8,64,64),dtype=torch.uint8)
    params=load_file(str(W))
    for mode in MODES:
        model=DepthNet(mode)
        model.core.load_state_dict(params)
        model.eval()
        with torch.no_grad():
            torch.testing.assert_close(model(x),model.core(x),atol=1.e-5,rtol=1.e-5)
        model.train()
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        for j in range(2):
            z,q=model(x,True)
            loss,aux=objective(mode,z,target,q,depth)
            assert z.shape==target.shape and torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            assert model.join.weight.grad.abs().sum()>0
            if j:assert model.views.texture.weight.grad.abs().sum()>0
            if mode!='context':assert model.views.surface.weight.grad.abs().sum()>0
            if j and mode=='visibility':
                opt.zero_grad(set_to_none=True)
                partial(model(x),target).backward()
                assert model.views.surface.weight.grad.abs().sum()>0
            opt.step()
    print('ordered first hit, exact prior initialization, 3 arms, residual and direct depth gradients OK')


if __name__=='__main__':
    assert __debug__
    smoke()

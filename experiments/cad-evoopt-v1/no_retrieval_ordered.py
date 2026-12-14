"""The same 64^3 network, with a fixed-order adjoint for the eight static cameras."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch
import torch.nn.functional as F
from no_retrieval_fit64 import Fine,GRID


def adjoint(g):
    # For align_corners=False the image center lies at (31.5,31.5).
    x,y=((g.reshape(-1,2)+1)*32-.5).unbind(1)
    view=torch.arange(x.numel())//(32**3)
    src=torch.arange(len(x))
    row=[];col=[];weight=[]
    for u in (x.floor(),x.floor()+1):
        for v in (y.floor(),y.floor()+1):
            mask=(u>=0)&(u<64)&(v>=0)&(v<64)
            row.append((view*4096+v.long()*64+u.long())[mask])
            col.append(src[mask])
            weight.append(((1-(x-u).abs())*(1-(y-v).abs()))[mask])
    indices=torch.stack([torch.cat(row),torch.cat(col)])
    return torch.sparse_coo_tensor(indices,torch.cat(weight),(8*4096,8*32**3)).coalesce().to_sparse_csr()


class Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,g,m):
        ctx.mat=m
        return F.grid_sample(x,g.repeat(len(x)//8,1,1,1),align_corners=False)

    @staticmethod
    def backward(ctx,grad):
        b,c=len(grad)//8,grad.shape[1]
        rhs=grad.reshape(b,8,c,32**3).permute(1,3,0,2).reshape(8*32**3,b*c)
        out=torch.sparse.mm(ctx.mat,rhs.float())
        return out.reshape(8,4096,b,c).permute(2,0,3,1).reshape(b*8,c,64,64),None,None


def interp(n):
    # Exact align_corners=False, 2x linear interpolation including both boundaries.
    return F.interpolate(torch.eye(n).unsqueeze(0),scale_factor=2,mode='linear',align_corners=False)[0]


def up(x,m):
    dtype=x.dtype
    with torch.autocast('cuda',enabled=False):
        y=x.float()
        for _ in range(3):
            y=(y@m).movedim(4,2)
        return y.to(dtype)


class Ordered(Fine):
    def __init__(self):
        super().__init__()
        self.register_buffer('project_t',adjoint(GRID),persistent=False)
        self.register_buffer('m8',interp(8),persistent=False)
        self.register_buffer('m16',interp(16),persistent=False)

    def forward(self,x):
        b=len(x)
        v=x.transpose(1,2).reshape(-1,3,64,64).float()/255.
        inp=torch.cat([v,self.conv(v).float()],dim=1)
        xyz=Project.apply(inp,self.screen,self.project_t)
        a=self.early(xyz.reshape(b,128,32,32,32).contiguous(memory_format=torch.channels_last_3d))
        mid=self.coarse(a)
        u=self.up(mid+up(self.deep(mid),self.m8))
        features=torch.cat((a,up(u,self.m16)),dim=1)
        z=self.finish(features).float().reshape(b,2,2,2,32,32,32)
        return z.permute(0,4,1,5,2,6,3).reshape(b,64,64,64)


def configure():
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(3)
    assert torch.cuda.device_count()==1 and 'A6000' in torch.cuda.get_device_name()
    assert torch.cuda.mem_get_info()[0]>40*2**30
    torch.cuda.set_per_process_memory_fraction(.55)


def verify():
    # Compare both operators against the native CPU kernels, including borders.
    torch.set_num_threads(2)
    torch.manual_seed(9)
    u=torch.randn(16,2,64,64,requires_grad=True)
    v=F.grid_sample(u,GRID.repeat(2,1,1,1),align_corners=False)
    g=torch.randn_like(v)
    target=torch.autograd.grad((v*g).sum(),u)[0]
    w=Project.apply(u,GRID,adjoint(GRID))
    got=torch.autograd.grad((w*g).sum(),u)[0]
    torch.testing.assert_close(v,w,atol=0,rtol=0)
    torch.testing.assert_close(got,target,atol=3e-5,rtol=1e-5)
    err=float((got-target).abs().max())
    for n in [8,16]:
        x=torch.randn(1,2,n,n,n,requires_grad=True)
        a=F.interpolate(x,scale_factor=2,mode='trilinear',align_corners=False)
        b=up(x,interp(n))
        torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
        dy=torch.randn_like(a)
        torch.testing.assert_close(torch.autograd.grad(a,x,dy)[0],torch.autograd.grad(b,x,dy)[0],rtol=1e-5,atol=3e-6)
    return err

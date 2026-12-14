"""Orthographic camera backprojection on CPU. No mesh or scores as input."""
import numpy as np
import torch
import torch.nn.functional as F
from iter27_planes import SCREEN
from iter32_grid import N,STEP


def sampling_grid():
    centers=(np.arange(N)-(N-1)*.5)*STEP
    xyz=np.stack(np.meshgrid(centers,centers,centers,indexing='ij'),-1).reshape(-1,3)
    # align_corners=False: world 0 maps to pixel 15.5 at 32px, 127.5 at 256px.
    xy=np.einsum('vi,aki->avk',xyz,SCREEN)/128.
    return torch.from_numpy(xy.astype('float32')).reshape(8,N,N*N,2)


GRID=sampling_grid()


def lift(images,permuted=False):
    """[batch,3,8192] uint8 from iter2_retrieval.features; view order is fixed."""
    b=len(images)
    v=images.reshape(b,3,8,N,N).float()/255
    fg,inverted,edge=v.unbind(1)
    shade=torch.clamp(fg-inverted,0,1)
    x=torch.stack([fg,edge,shade],2)
    if permuted:x=x[:,[6,2,3,7,1,4,5,0]]
    samples=F.grid_sample(x.reshape(-1,3,N,N),GRID.repeat(b,1,1,1),
                          mode='bilinear',padding_mode='zeros',align_corners=False)
    return samples.reshape(b,24,N,N,N)


def check():
    # Each view has a different constant foreground and a linear edge ramp along u.
    img=torch.zeros(2,3,8,N,N,dtype=torch.uint8)
    img[:,0]=torch.arange(160,240,10).view(8,1,1)
    img[:,1]=100
    img[:,2]=torch.arange(N)*8
    a=lift(img)
    b=lift(img,True)
    assert a.shape==(2,24,N,N,N) and torch.equal(a[0],a[1])
    # The two camera frusta differ near the grid border. Compare their common center.
    assert not torch.allclose(a,b)
    torch.testing.assert_close(a[:,18,14:18,14:18,14:18],b[:,0,14:18,14:18,14:18])
    for i,(x,y,z) in enumerate([(18,16,14),(12,15,18)]):
        u=(SCREEN[:,0]@((np.array([x,y,z])-15.5)*STEP))/8+15.5
        expected=np.stack([np.arange(160,240,10),8*u,np.arange(60,140,10)],1)/255
        assert np.allclose(a[i,:,x,y,z].numpy(),expected.ravel(),atol=1.e-6)
    print('sampling grid checks passed')

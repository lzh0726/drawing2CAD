"""Predict material fractions from eight registered (foreground, ink, shade) triples."""
import torch
from torch import nn
from torch.nn import functional as F


def block(cin,cout,kernel,stride=1):
    return nn.Sequential(nn.Conv3d(cin,cout,kernel,stride,padding=int(kernel==3),bias=False),
                         nn.BatchNorm3d(cout),nn.SiLU())


class Network(nn.Module):
    """6,045 parameters, 19,464,192 convolution MACs per 32-cubed grid.

    Seed torch before construction. The skip preserves thin walls at 32 cubed.
    The coarse path sees 24 input cells per axis before the two interpolations.
    """
    def __init__(self):
        super().__init__()
        self.fuse=block(24,8,1)
        self.local=nn.Sequential(block(8,8,2,2),block(8,8,3))
        self.context=nn.Sequential(nn.AvgPool3d(2),block(8,8,3),block(8,8,3))
        self.head=nn.Sequential(block(16,4,1),nn.Conv3d(4,1,1))

    def forward(self,z):
        fine=self.fuse(z)
        local=self.local(fine)
        coarse=self.context(local)
        local=local+F.interpolate(coarse,scale_factor=2,mode='trilinear',align_corners=False)
        large=F.interpolate(local,scale_factor=2,mode='trilinear',align_corners=False)
        return self.head(torch.cat((fine,large),dim=1)).squeeze(1)


def loss(logits,target):
    """Equal weight per part. Keep fractional targets intact even near thin walls."""
    p=logits.sigmoid().flatten(1)
    y=target.flatten(1)
    # Squared Dice has its optimum at p=y even for partially occupied cells.
    dice=(2*(p*y).sum(1)+1)/((p.square()+y.square()).sum(1)+1)
    # Weight whole cells by inverse class mass. Positive-only weighting would
    # push partial cells towards solid. Empty or full grids have one active term.
    fg=y.sum(1,keepdim=True)
    bg=y.size(1)-fg
    weight=y/fg.clamp_min(1.e-6)+(1-y)/bg.clamp_min(1.e-6)
    bce=F.binary_cross_entropy_with_logits(logits.flatten(1),y,reduction='none')
    return (1-dice+(weight*bce).sum(1)/weight.sum(1)).mean()

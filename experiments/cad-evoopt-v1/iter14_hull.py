"""Soft visual hull from registered orthographic masks. No depth or CAD labels."""
import numpy as np
from camera_symmetry import DIRS

SIDE = 28
# The two horizontal screen axes bound |x+y| and |x-y| by 16 sqrt(2).
# This common cube also contains the tighter vertical bound |z| <= 16 sqrt(3/2).
STEP = 32 * np.sqrt(2.) / SIDE
OPPOSITE = [DIRS.index(tuple(-v for v in d)) for d in DIRS[:4]]
NAMES = ('hull_iou', 'volume_gap', 'thickness_x', 'thickness_y', 'thickness_z',
         'surface_x', 'surface_y', 'surface_z')


def _maps():
    axis = (np.arange(SIDE) - (SIDE - 1) / 2) * STEP
    x,y,z = np.meshgrid(axis,axis,axis,indexing='ij')
    for a,b,c in DIRS[:4]:
        # right=Z cross forward, down=right cross forward, both normalized.
        # Keep the 3-D box center at the common pixel center in all views.
        u = 15.5 + (-b*x + a*y) / np.sqrt(2.)
        v = 15.5 + (a*c*x + b*c*y - 2*z) / np.sqrt(6.)
        # Zero padding prevents clipped samples from copying boundary pixels.
        i = np.floor(u).astype(int).clip(-1,31)
        j = np.floor(v).astype(int).clip(-1,31)
        dx,dy = (u-i).clip(0,1),(v-j).clip(0,1)
        index = (1+j)*34 + (1+i)
        yield index.ravel(), dx.ravel().astype('f'), dy.ravel().astype('f')


MAPS = tuple(_maps())


def hull(desc):
    """Return (N,28,28,28) uint8 soft occupancy, axes X,Y,Z, in image units."""
    if desc.shape[1:] != (3,8192) or desc.dtype != np.uint8:
        raise ValueError('Expected uint8 (N,3,8192) from iter5_pairs.features')
    n = len(desc)
    masks = desc[:,0].reshape(n,8,32,32)
    # Each antipodal view has the same silhouette with reversed horizontal axis.
    pairs = .5 * (masks[:,:4].astype('f') + masks[:,OPPOSITE,:,::-1])
    pairs = np.pad(pairs,((0,0),(0,0),(1,1),(1,1))).reshape(n,4,34*34)
    occ = np.full((n,SIDE**3),255,dtype='f')
    for k,(idx,dx,dy) in enumerate(MAPS):
        img = pairs[:,k]
        row0 = img[:,idx]*(1-dx) + img[:,idx+1]*dx
        row1 = img[:,idx+34]*(1-dx) + img[:,idx+35]*dx
        np.minimum(occ,row0*(1-dy) + row1*dy,out=occ)
    return np.rint(occ).astype('uint8').reshape(n,SIDE,SIDE,SIDE)


def compare(a,b):
    """Symmetric shape cues. Thickness and surface differences refer to hulls only."""
    if a.shape != b.shape or a.shape[1:] != (SIDE,)*3:
        raise ValueError('Expected matching hull batches')
    x,y = a.astype('f'),b.astype('f')
    def total(t):
        return t.sum(tuple(range(1,t.ndim)),dtype=np.float64)
    def gap(u,v):
        return total(abs(u-v))/np.maximum(total(abs(u))+total(abs(v)),1)
    vx,vy = total(x),total(y)
    shared = total(np.minimum(x,y))
    cols = [shared/np.maximum(vx+vy-shared,1),abs(vx-vy)/np.maximum(vx+vy,1)]
    for axis in (1,2,3):
        cols.append(gap(x.sum(axis),y.sum(axis)))
    for axis in (1,2,3):
        cols.append(gap(np.diff(x,axis=axis),np.diff(y,axis=axis)))
    return np.column_stack(cols)

"""Estimate an axis-aligned extrusion from eight registered orthographic views.

half_px is half the length along axis in world units times the common px/unit.
Compare 2*half_px/max_image_span with bbox_size[axis]/max_projected_mesh_span,
where spans use all 8 views and both screen axes. Never normalize each view.
Confidence is a geometric consistency score, not a calibrated probability.
"""
import numpy as np
from camera_symmetry import DIRS


D = np.asarray(DIRS)
SCREEN = np.array([[(-b/np.sqrt(2),a/np.sqrt(2),0),
                    (a*c/np.sqrt(6),b*c/np.sqrt(6),-2/np.sqrt(6))] for a,b,c in D])
DIAG = np.array([[1,1],[1,-1]])


def _neighborhood(mask):
    p = np.pad(mask, ((0,0),(1,1),(1,1)))
    return [p[:,y:y+256,x:x+256] for y in range(3) for x in range(3)]


def _estimate(axis, edges, dilated):
    # For a Z extrusion, rectifying to z=0 gives q=(x,y)-(a,b)*z/c.
    # Supports along (1,+/-1) expand by 2h or 0 depending on (a,b).
    # The same argument applies to X and Y by dropping the chosen axis.
    signs = np.delete(D,axis,axis=1)
    proj = np.delete(SCREEN,axis,axis=2)
    inv = np.linalg.inv(proj)
    flat = [xy @ m.T for xy,m in zip(edges,inv)]
    bounds = []
    for pts in flat:
        p = pts @ DIAG.T
        bounds.append(np.stack((p.max(0),-p.min(0))))
    weight = np.where(signs @ DIAG.T == 0,-1.,1.)
    hs = (np.array(bounds)*weight[:,None,:]).sum(0)/8
    h = max(0.,float(np.median(hs)))
    spread = float(np.max(abs(hs-h)))

    # The near endcap reprojects to q+s*h on the common section. Count an
    # edge only if it is supported by all four lateral directions, using
    # each opposite-endcap pair as one vote. Measure pair agreement separately.
    _,groups = np.unique(signs,axis=0,return_inverse=True)
    order = np.argsort(groups)
    support,symmetry = [],[]
    for i,q in enumerate(flat):
        p = q[None,:,:]+(signs[i]-signs)[:,None,:]*h
        uv = np.floor(p @ proj.transpose(0,2,1)+128).astype(np.int32)
        x,y = uv.transpose(2,0,1)
        hit = dilated[np.arange(8)[:,None],y.clip(0,255),x.clip(0,255)]
        hit &= (x>=0)&(x<256)&(y>=0)&(y<256)
        support.append(hit[order].reshape(4,2,-1).any(1).all(0).mean())
        opposite = np.flatnonzero((groups==groups[i]) & (np.arange(8)!=i)).item()
        symmetry.append(hit[opposite].mean())
    cover,pair = float(np.mean(support)),float(np.mean(symmetry))
    # At subpixel thickness the two rims merge; an exact match can be spurious.
    score = cover*pair*min(1.,h/2)*np.exp(-.5*(spread/(1.5+.025*h))**2)
    return dict(axis=axis,half_px=h,confidence=float(score),support=cover,
                symmetry=pair,spread_px=spread)


def estimate(gray,axis=None):
    """Ordered uint8 gray views with a white background, axis=0/1/2 for X/Y/Z.
    The unshifted pixel origin is (127.5,127.5), the 3-D AABB center. A blind
    axis choice favors corroborated rims. A box may have three equally valid axes.
    """
    if gray.shape!=(8,256,256) or gray.dtype!=np.uint8 or axis not in (0,1,2,None):
        raise ValueError('Expect 8x256x256 uint8 and an optional axis 0,1,2')
    fg = gray<232
    edge = (gray<32) | (fg & ~np.logical_and.reduce(_neighborhood(fg)))
    if not np.all(edge.any((1,2))):
        raise ValueError('Empty view')
    pts = [np.argwhere(m)[:,::-1]-127.5 for m in edge]
    dilated = np.logical_or.reduce(_neighborhood(edge))
    if axis is not None:return _estimate(int(axis),pts,dilated)
    return max((_estimate(j,pts,dilated) for j in range(3)),key=lambda r:r['confidence'])

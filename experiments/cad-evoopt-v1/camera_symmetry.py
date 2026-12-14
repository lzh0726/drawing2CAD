"""Screen 16 object orientations by permuting the eight orthographic silhouettes."""
import numpy as np


DIRS = ((1,-1,1), (-1,-1,1), (-1,1,1), (1,1,1),
        (1,1,-1), (1,-1,-1), (-1,-1,-1), (-1,1,-1))


def _orientations():
    # Stable ties: identity, pure yaw, remaining proper rotations, then reflections.
    for mx,mz in ((False,False),(True,True),(True,False),(False,True)):
        for turns in range(4):
            indices=[]
            for x,y,z in DIRS:
                # Pull the target camera back by inverse yaw, then the reflections.
                for _ in range(turns):
                    x,y=y,-x
                indices.append(DIRS.index((-x if mx else x,y,-z if mz else z)))
            yield 90*turns,mx,mz,indices


ORIENTATIONS=tuple(_orientations())


def rank(ref,pred):
    """Return descending mean per-camera IoU for X mirror, Z mirror, then Z rotation."""
    ref,pred=np.asarray(ref),np.asarray(pred)
    if ref.shape!=(8,128,128) or pred.shape!=ref.shape or ref.dtype!=bool or pred.dtype!=bool:
        raise ValueError('Expected two boolean silhouette arrays of shape (8,128,128)')
    scores=[]
    for degrees,mx,mz,indices in ORIENTATIONS:
        # right = Z cross fwd reverses under the XY-plane determinant (-1 for mx).
        # up = fwd cross right reverses only under mz, including for downward pixel Y.
        view=pred[indices,::(-1 if mz else 1),::(-1 if mx else 1)]
        intersection=np.count_nonzero(ref & view,axis=(1,2))
        union=np.count_nonzero(ref | view,axis=(1,2))
        iou=np.divide(intersection,union,out=np.ones(8),where=union!=0)
        scores.append(dict(z_deg=degrees,mirror_x=mx,mirror_z=mz,sil=float(iou.mean())))
    return sorted(scores,key=lambda s:-s['sil'])

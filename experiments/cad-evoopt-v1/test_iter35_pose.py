"""Synthetic geometry only. No files, model or dataset required."""
from itertools import permutations,product
import unittest
import numpy as np
from camera_symmetry import DIRS
from iter35_pose_screen import orient,select,silhouettes,summarize


def basis(d):
    x,y,z=d
    return np.array([[-y,x,0],[x*z/np.sqrt(3),y*z/np.sqrt(3),-2/np.sqrt(3)]])/np.sqrt(2)


def project(r):
    # Four asymmetric spheres reprojected independently at the destination pose.
    xyz=np.array([[-6,2,0],[4,5,1],[0,-3,4],[3,0,-7]])@r.T
    radius=np.array([3.,2.2,1.6,2.3])
    xy=np.stack([xyz@basis(d).T for d in DIRS])
    size=((xy+radius[:,None]).max(1)-(xy-radius[:,None]).min(1)).max()
    pixels=(np.indices((32,32))[::-1].reshape(2,-1).T-15.5)*size/24
    dist=np.linalg.norm(pixels-xy[:,:,None,:],axis=-1)
    return (dist<=radius[:,None]).any(1).reshape(8,32,32).astype(float)


class TestPose(unittest.TestCase):
    def test_rotations(self):
        rotations=[r for p in permutations(range(3)) for signs in product((1,-1),repeat=3)
                   if np.linalg.det(r:=np.eye(3,dtype=int)[list(p)]*signs)>0]
        def view(r,d):
            j=DIRS.index(tuple(r@d))
            return j,basis(DIRS[j])@r@basis(d).T
        plans=[[view(r,d) for d in DIRS] for r in rotations]
        src=project(rotations[0])
        for k,r in enumerate(rotations):
            ref=project(r)
            pick=select(ref,src,plans)
            self.assertEqual(pick['k'],k)
            self.assertGreater(pick['best'],.73)
            if abs(r[2,2])==1:np.testing.assert_array_equal(orient(src,plans[k]),ref)

    def test_identity_tie_and_gray(self):
        masks=np.zeros((3,8192),np.uint8)
        masks[0]=255
        data=silhouettes(masks)
        masks[1:]=200
        np.testing.assert_array_equal(data,silhouettes(masks))
        plans=[[(i,np.eye(2)) for i in range(8)]]*24
        self.assertEqual(select(data,data,plans)['k'],0)

    def test_guard(self):
        rows={'old':dict(reg=.7,identity=.7),'alias':dict(reg=.61,identity=.69),
              'weak':dict(reg=.60,identity=.68,best=.69,gain=.01),
              'strong':dict(reg=.63,identity=.62,best=.72,gain=.10)}
        counts=summarize({'one':dict(incumbent='old',rows=rows)})
        self.assertEqual([v['programs'] for v in counts.values()],[3,2,2,1])
        self.assertEqual(counts['crossed']['cases'],1)


if __name__=='__main__':unittest.main()

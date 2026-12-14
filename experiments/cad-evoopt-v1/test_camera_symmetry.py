import unittest

import numpy as np

from camera_symmetry import rank


def project(points):
    directions=((1,-1,1),(-1,-1,1),(-1,1,1),(1,1,1),
                (1,1,-1),(1,-1,-1),(-1,-1,-1),(-1,1,-1))
    masks=np.zeros((8,128,128),dtype=bool)
    for i,d in enumerate(directions):
        fwd=d/np.linalg.norm(d)
        right=np.cross([0,0,1],fwd)
        right/=np.linalg.norm(right)
        up=np.cross(fwd,right)
        up/=np.linalg.norm(up)
        col,row=np.rint(63.5+points@np.stack([right,-up],axis=1)).astype(int).T
        masks[i,row,col]=True
    return masks


class SymmetryTests(unittest.TestCase):
    def test_against_point_projection(self):
        points=np.random.default_rng(42).uniform([-28,-18,-14],[12,34,20],(800,3))
        pred=project(points)
        for mx in (False,True):
            for mz in (False,True):
                reflected=points*np.array([-1 if mx else 1,1,-1 if mz else 1])
                for degrees in (0,90,180,270):
                    with self.subTest(mx=mx,mz=mz,degrees=degrees):
                        theta=np.deg2rad(degrees)
                        c,s=np.cos(theta),np.sin(theta)
                        rot=np.array([[c,-s,0],[s,c,0],[0,0,1]])
                        ref=project(reflected@rot.T)
                        result=rank(ref,pred)
                        self.assertEqual(result[0],dict(z_deg=degrees,mirror_x=mx,mirror_z=mz,sil=1.))
                        # Compare a non-perfect overlap against a direct camera-by-camera calculation.
                        expected=np.mean([(a & b).sum()/(a | b).sum() for a,b in zip(ref,pred)])
                        self.assertAlmostEqual(next(r['sil'] for r in result if r['z_deg']==0
                                                    and not r['mirror_x'] and not r['mirror_z']),expected)

    def test_ties(self):
        masks=np.ones((8,128,128),dtype=bool)
        result=rank(masks,masks)
        self.assertEqual(len(result),16)
        self.assertEqual(result[:4],[dict(z_deg=z,mirror_x=False,mirror_z=False,sil=1.)
                                     for z in (0,90,180,270)])


if __name__=='__main__':
    unittest.main()

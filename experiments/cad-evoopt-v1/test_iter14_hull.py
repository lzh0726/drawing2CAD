"""Analytic ray/box tests at the registered scale. Run with python test_iter14_hull.py."""
import unittest
import numpy as np
from iter14_hull import DIRS, SIDE, STEP, NAMES, OPPOSITE, hull, compare


def render(boxes):
    # Independent forward projection, 4x4 subpixel samples per mask pixel.
    pv = (np.arange(128)+.5)/4-16
    u,v = np.meshgrid(pv,pv)
    masks = []
    for d in DIRS:
        f = d/np.linalg.norm(d)
        r = np.cross([0,0,1],f)
        r /= np.linalg.norm(r)
        origins = u[...,None]*r - v[...,None]*np.cross(f,r)
        hit = np.zeros_like(u,dtype=bool)
        for lo,hi in boxes:
            a,b = (lo-origins)/f,(hi-origins)/f
            hit |= np.minimum(a,b).max(2) <= np.maximum(a,b).min(2)
        masks.append(hit.reshape(32,4,32,4).mean((1,3)))
    desc = np.zeros((3,8192),np.uint8)
    desc[0] = np.rint(np.array(masks).ravel()*255)
    return desc


class TestHull(unittest.TestCase):
    def test_registered_asymmetric(self):
        # The upper boss is away from the 3-D box center. No per-view crop.
        desc = render([([-10,-7,-7],[10,7,-4]),([4,-5,-4],[10,2,7])])
        masks = desc[0].reshape(8,32,32)
        np.testing.assert_array_equal(masks[:4],masks[OPPOSITE,:,::-1])
        h = hull(desc[None])[0]
        def sample(x,y,z):
            return h[tuple(np.rint(np.array([x,y,z])/STEP+(SIDE-1)/2).astype(int))]
        self.assertGreater(sample(7,-2,4),240)
        self.assertGreater(sample(-7,-2,-6),220)
        self.assertEqual(sample(-7,-2,4),0)
        rev = desc.copy()
        rev[0] = masks[:,::-1,::-1].ravel()
        np.testing.assert_array_equal(h[::-1,::-1,::-1],hull(rev[None])[0])

    def test_same_outline_different_material(self):
        # A solid cube and a thin open-top tray share all eight outlines.
        solid = render([([-8,-8,-8],[8,8,8])])
        tray = render([([-8,-8,-8],[8,8,-7]),([-8,-8,-7],[-7,8,8]),
                       ([7,-8,-7],[8,8,8]),([-7,-8,-7],[7,-7,8]),([-7,7,-7],[7,8,8])])
        np.testing.assert_array_equal(solid,tray)
        self.assertLess((16**3 - 14**2*15)/16**3,.29)
        a,b = hull(np.stack([solid,tray]))
        np.testing.assert_array_equal(a,b)

    def test_compare(self):
        a = render([([-9,-8,-7],[9,8,7])])
        b = render([([-9,-8,-2],[9,8,2])])
        x = hull(np.stack([a,b]))
        self.assertEqual(x.dtype,np.uint8)
        self.assertEqual(x.shape,(2,SIDE,SIDE,SIDE))
        same = compare(x,x)
        np.testing.assert_array_equal(same[:,0],1)
        np.testing.assert_array_equal(same[:,1:],0)
        diff = compare(x,x[::-1])
        self.assertEqual(diff.shape,(2,len(NAMES)))
        np.testing.assert_array_equal(diff[0],diff[1])
        self.assertTrue(((diff>=0)&(diff<=1)).all())
        self.assertGreater(diff[0,4],.2)
        self.assertLess(diff[0,0],.7)


if __name__=='__main__':
    unittest.main()

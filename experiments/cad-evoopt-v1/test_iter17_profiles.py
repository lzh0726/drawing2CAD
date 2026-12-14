"""Analytic volume checks for binary STL marginals. No real part data required."""
from itertools import product
import struct
import unittest
import numpy as np
from iter17_profiles import profile


def stl(faces):
    return bytes(80)+struct.pack('<I',len(faces))+b''.join(
        struct.pack('<3f9fH',0,0,0,*f.ravel(),0) for f in faces)


def box(dims,center=(0,0,0)):
    corners=(np.array(list(product((0,1),repeat=3)))-.5)*dims+center
    return corners[[[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],
                    [2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]]]


def expected(parts):
    # Analytic centroid and scalar second moment of signed axis-aligned boxes.
    d=np.array([p[0] for p in parts])
    c=np.array([p[1] for p in parts])
    m=d.prod(1)*[p[2] for p in parts]
    center=m@c/m.sum()
    scale=np.sqrt(2*m@np.sum(d*d/12+(c-center)**2,axis=1)/m.sum())
    cuts=center[:,None]+scale*np.arange(-7,8)*3/16
    below=np.clip((cuts-c[:,:,None])/d[:,:,None]+.5,0,1)
    cdf=np.einsum('i,ijk->jk',m,below)/m.sum()
    return np.diff(cdf,axis=1,prepend=0.,append=1.)


class TestProfiles(unittest.TestCase):
    def test_box_and_thin_plate(self):
        for dims in ([8,4,6],[8,4,1/16384],[1,1,1]):
            p=profile(stl(box(dims)))
            self.assertEqual(p.shape,(3,16))
            np.testing.assert_allclose(p.sum(1),1.,atol=1.e-12)
            np.testing.assert_allclose(p,expected([(dims,[0,0,0],1)]),atol=1.e-12)

    def test_offset_cavity(self):
        solid=box([8,6,4])
        wall=np.concatenate([solid,box([4,4,2],[1,0,0])[:,::-1]])
        p=profile(stl(wall))
        want=expected([([8,6,4],[0,0,0],1),([4,4,2],[1,0,0],-1)])
        np.testing.assert_allclose(p,want,atol=1.e-12)
        self.assertGreater(np.abs(p-profile(stl(solid))).sum(),.2)
        np.testing.assert_allclose(profile(stl(wall[:,::-1]*8+[16,32,-100])),p,atol=1.e-12)

    def test_sloped_faces(self):
        # X on this tetrahedron is a cubic-spline CDF at 0,1,2,3.
        pts=np.array([[0.,0,0],[1,1,0],[2,0,1],[3,0,0]])
        faces=pts[[[0,2,1],[0,1,3],[0,3,2],[1,2,3]]]
        scale=np.sqrt(np.square(pts-pts.mean(0)).sum()/10)
        s=1.5+scale*np.arange(-7,8)*3/16
        cdf=np.maximum(0,s[:,None]-np.arange(4))**3@np.array([1,-3,3,-1])/6
        np.testing.assert_allclose(profile(stl(faces))[0],np.diff(cdf,prepend=0.,append=1.),atol=1.e-12)

    def test_clamped_tail_and_unusable(self):
        part=np.concatenate([box([8,8,8]),box([1,1,1],[30,0,0])])
        p=profile(stl(part))
        self.assertAlmostEqual(p[0,-1],1/513)
        for raw in (b'',stl(part)[:-1],stl(part[1:]),stl(part*np.nan),stl(part*0)):
            self.assertIsNone(profile(raw))


if __name__=='__main__':unittest.main()

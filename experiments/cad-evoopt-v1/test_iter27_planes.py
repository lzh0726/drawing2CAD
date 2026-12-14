"""Analytic orthographic ray intersections, without a CAD kernel or reference data."""
import unittest
import numpy as np
from iter27_planes import D, estimate


def render(axis,h,drill=False,section=(82.,50.)):
    # Hit a rectangular prism minus an offset circular through bore.
    dims = np.insert(section,axis,h)
    u,v = np.meshgrid(np.arange(256)-127.5,np.arange(256)-127.5)
    views = []
    for ray in D:
        f = ray/np.linalg.norm(ray)
        right = np.cross([0,0,1],f)
        right /= np.linalg.norm(right)
        origin = u[...,None]*right - v[...,None]*np.cross(f,right)
        t0,t1 = (-dims-origin)/f,(dims-origin)/f
        near,far = np.maximum(t0,t1).min(2),np.minimum(t0,t1).max(2)
        valid = near>=far
        xyz = origin+near[...,None]*f
        cap = np.isclose(abs(xyz[...,axis]),h)
        margin = np.sort(dims-abs(xyz),axis=2)[...,1]
        lines = margin<1.4
        if drill:
            def radial(p):
                return np.linalg.norm(np.delete(p,axis,axis=2)-[27.,-8.],axis=2)-23.
            bore = radial(xyz)
            valid &= ~((bore<0)&(radial(origin+far[...,None]*f)<0))
            lines |= cap & (abs(bore)<.9)
            cap &= bore>=0
        views.append(np.where(~valid,255,np.where(lines,0,np.where(cap,190,120))))
    return np.array(views,dtype=np.uint8)


class TestPlanes(unittest.TestCase):
    def test_box(self):
        # All three axes are valid for a rectangular block.
        views=render(2,24)
        for j,h in enumerate((82,50,24)):
            r=estimate(views,j)
            self.assertLess(abs(r['half_px']-h),1.)
            self.assertGreater(r['symmetry'],.95)
        self.assertGreater(estimate(views)['confidence'],.35)

    def test_cube(self):
        r=estimate(render(2,56,section=(56.,56.)))
        self.assertLess(abs(r['half_px']-56),1.)
        self.assertGreater(r['confidence'],.35)

    def test_hole(self):
        for j in range(3):
            r=estimate(render(j,12,True))
            self.assertEqual(r['axis'],j)
            self.assertLess(abs(r['half_px']-12),1.)
            self.assertGreater(r['confidence'],.55)

    def test_misregistered(self):
        a=render(2,12,True)
        b=np.stack([np.roll(v,(i*11%33-11,i*7%37-17),axis=(0,1)) for i,v in enumerate(a)])
        self.assertLess(estimate(b)['confidence'],.3*estimate(a)['confidence'])

    def test_collapsed(self):
        self.assertLess(estimate(render(2,.45),axis=2)['confidence'],.35)


if __name__=='__main__':unittest.main()

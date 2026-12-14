import numpy as np
import unittest
from test_iter27_planes import render
from iter28_section import X,Y,PALETTE,D,extract
from iter28_gate import verify,accept


def sample(axis,h,pocket=False):
    raw=render(axis,h,drill=True)
    if pocket:
        bottom=D[:,axis]<0
        raw[bottom]=render(axis,h)[bottom]
    return np.where(raw==190,PALETTE[axis,:,None,None],raw).astype('uint8')


class TestBackproject(unittest.TestCase):
    def test_through(self):
        ref=(np.abs(X)<=82)&(np.abs(Y)<=50)&(((X-27)**2+(Y+8)**2)>23**2)
        for axis in range(3):
            for h in (6,12,24):
                g=sample(axis,h)
                pred=extract(g)
                self.assertEqual(pred['axis'],axis)
                self.assertLess(abs(pred['half_px']-h),1.)
                self.assertGreater((ref&pred['mask']).sum()/(ref|pred['mask']).sum(),.93)
                self.assertTrue(accept(verify(g,pred)))

    def test_mismatched_caps(self):
        for axis in range(3):
            g=sample(axis,12,True)
            pred=extract(sample(axis,12))
            self.assertFalse(accept(verify(g,pred)))

    def test_wrong_axis_length(self):
        for axis in range(3):
            g=sample(axis,24)
            pred=extract(g)
            pred['half_px']=14.
            self.assertFalse(accept(verify(g,pred)))


if __name__=='__main__':unittest.main()

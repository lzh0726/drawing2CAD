import unittest
import numpy as np
from iter45_slot import propose


def plate(thickness=1.):
    a=np.zeros((32,32,32),dtype=np.float32)
    a[6:26,6:26,12:20]=thickness
    return a


class TestSlot(unittest.TestCase):
    def test_axes_and_open_slot(self):
        a=plate()
        h=a.copy()
        h[10:14,6:16,:]=0
        for axis,box in enumerate([(0,10,6,32,14,16),(6,0,10,16,32,14),(10,6,0,14,16,32)]):
            def turn(x):return x.transpose(np.roll([0,1,2],axis+1))
            self.assertEqual(propose(turn(a),turn(h)),box)

    def test_no_excess(self):
        a=plate()
        for h in (a,a*.30,np.ones_like(a)):
            self.assertIsNone(propose(a,h))
        self.assertIsNone(propose(a*0,a))

    def test_thin_sheet(self):
        a=plate()
        a[:]=0
        a[6:26,6:26,16]=.08
        h=a*.4
        self.assertIsNone(propose(a,h))
        h[11:15,15:22,16]=.004
        self.assertEqual(propose(a,h),(11,15,0,15,22,32))

    def test_blind_floor(self):
        a=plate()
        h=a.copy()
        h[10:14,10:17,:]=0
        a[10:14,10:17,12]=.08
        h[10:14,10:17,12]=.06
        self.assertIsNone(propose(a,h))

    def test_mass_limits(self):
        a=plate()
        for w,d in [(3,1),(2,2),(12,11),(20,20)]:
            h=a.copy()
            h[6:6+w,6:6+d,:]=0
            if w*d==4:self.assertEqual(propose(a,h),(6,6,0,8,8,32))
            else:self.assertIsNone(propose(a,h))

    def test_choose_larger_net_gain(self):
        a=plate()
        h=a.copy()
        h[7:12,9:15,:]=.2
        h[15:19,14:20,:]=0
        self.assertEqual(propose(a,h),(15,14,0,19,20,32))


if __name__=='__main__':unittest.main()

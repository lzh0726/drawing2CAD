import unittest
import numpy as np
from iter28_prism import build as previous
from iter30_circles import build,clear


box=(np.array([[-12,-10],[12,-10],[12,10],[-12,10]],float),None)
def circle(x,r):return (None,(x,0,r))


class Circles(unittest.TestCase):
    def test_small_holes(self):
        y,x=np.ogrid[-192:193,-192:193]
        for r in (4,5,6,7,8,9):
            m=(abs(x)<=50)&(abs(y)<=30)&(x*x+y*y>r*r)
            new=build(m,2,4)
            self.assertIn('.circle(',new)
            if r<=7:self.assertIsNone(previous(m,2,4))
            else:self.assertEqual(new,previous(m,2,4))

    def test_polygon_and_circles(self):
        self.assertTrue(clear([box,circle(7.5,4)]))
        for x in (7.51,8,9,30):self.assertFalse(clear([box,circle(x,4)]))
        self.assertTrue(clear([circle(0,17),box]))
        self.assertFalse(clear([circle(0,16),box]))
        self.assertFalse(clear([circle(0,55),box,circle(14,4)]))
        self.assertFalse(clear([circle(0,55),box,circle(0,4)]))
        self.assertTrue(clear([circle(0,55),box,circle(17,4)]))

    def test_circle_clearance(self):
        self.assertTrue(clear([circle(0,16),circle(11.5,4)]))
        self.assertFalse(clear([circle(0,16),circle(11.51,4)]))
        self.assertTrue(clear([box,circle(-4.25,4),circle(4.25,4)]))
        self.assertFalse(clear([box,circle(-4.24,4),circle(4.25,4)]))
        self.assertFalse(clear([box,circle(0,6),circle(0,4)]))


if __name__=='__main__':unittest.main()

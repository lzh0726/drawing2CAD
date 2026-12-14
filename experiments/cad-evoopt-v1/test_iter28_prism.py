"""Synthetic sections only. Validate generated programs against the local CAD policy."""
import ast
from pathlib import Path
import runpy
import unittest

import numpy as np
from iter28_prism import build


policy=Path(__file__).resolve().parents[1]/'zerotocad-renders-100k-fullvit-20261201/cad_runtime/policy.py'
validate_code=runpy.run_path(str(policy))['validate_code']
y,x=np.ogrid[-192:193,-192:193]
plate=(abs(x)<=50)&(abs(y)<=30)
hole=(x-13)**2+(y+6)**2<=9**2


def calls(mask,axis=2):
    code=build(mask,axis,8,.5,(10,20,30))
    validate_code(code)
    return [c for c in ast.walk(ast.parse(code)) if isinstance(c,ast.Call)]


class TestPrism(unittest.TestCase):
    def test_placement(self):
        for j,origin in enumerate(((6,20,30),(10,24,30),(10,20,26))):
            ex,close,poly,wp=calls(plate.astype('uint8')*255,j)
            self.assertEqual(ast.literal_eval(wp.args[0]),('YZ','XZ','XY')[j])
            self.assertEqual(ast.literal_eval(wp.keywords[0].value),origin)
            self.assertEqual(ast.literal_eval(ex.args[0]),8)
            self.assertEqual(np.ptp(ast.literal_eval(poly.args[0]),axis=0).tolist(),[50.5,30.5])

    def test_offset_holes(self):
        for mask in [plate,x*x+y*y<=55**2]:
            ops=calls(mask&~hole)
            self.assertEqual(sum(c.func.attr=='circle' for c in ops),1+int(mask is not plate))
            self.assertAlmostEqual(ast.literal_eval(ops[1].args[0]),4.5,delta=.1)
            np.testing.assert_allclose([ast.literal_eval(a) for a in ops[2].args],[6.5,-3.])

    def test_concave_with_holes(self):
        slot=(abs(x+26)<6)&(abs(y)<15)
        ops=calls(plate&~(hole|slot|((x>30)&(y>10))))
        polys=[c for c in ops if c.func.attr=='polyline']
        self.assertEqual(sorted(len(ast.literal_eval(c.args[0])) for c in polys),[4,6])
        self.assertEqual(sum(c.func.attr=='circle' for c in ops),1)

    def test_reject(self):
        for m in [plate&False,plate|True,plate&(abs(x)>5),plate&~((x==0)&(y==0)),
                  plate|((x==51)&(y==31)),(plate&~hole)|((x==13)&(y==-6))]:
            self.assertIsNone(build(m,0,4))
        self.assertIsNone(build(plate,3,8))
        self.assertIsNone(build(plate,0,float('nan')))


if __name__=='__main__':unittest.main()

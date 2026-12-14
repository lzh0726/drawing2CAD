"""Synthetic data only. All score changes use the same paired bootstrap as the validation."""
import unittest
from unittest.mock import patch
import iter24_gate as gate
from iter20_score import FIELDS, NORM, compare


def cases(n, prefix, gain=.02):
    old=dict.fromkeys(FIELDS,.5)
    old['valid_single']=True
    return {prefix+str(i):dict(original=old.copy(),combined=dict(old,**{NORM:.5+gain})) for i in range(n)}


class TestGate(unittest.TestCase):
    def setUp(self):
        self.new=cases(512,'fresh')
        self.prior=cases(60,'old')
        self.report=dict(compare(self.new),fresh_passed=True,pooled=compare({**self.new,**self.prior}))

    def verify(self):
        gate.qualify(self.new,self.prior,self.report)

    def test_valid(self):
        self.verify()

    def test_populations(self):
        self.prior['fresh0']=self.prior.pop('old0')
        with self.assertRaises(ValueError):self.verify()
        self.prior=cases(60,'old')
        self.new.pop('fresh1')
        with self.assertRaises(ValueError):self.verify()

    def test_unqualified(self):
        for key,v in [('iou_scale_aligned',.1),('iou_raw',.45),('valid_single',False),('timeout',True)]:
            self.new=cases(512,'fresh')
            self.new['fresh0']['combined'][key]=v
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError,'No confirmation'):self.verify()
        self.new=cases(512,'fresh',.009)
        with self.assertRaisesRegex(ValueError,'No confirmation'):self.verify()
        self.new=cases(512,'fresh')
        self.prior=cases(60,'old',-.2)
        with self.assertRaisesRegex(ValueError,'No confirmation'):self.verify()

    def test_report_mismatch(self):
        self.report['metrics'][NORM]['new']=.7
        with self.assertRaisesRegex(ValueError,'differs'):self.verify()

    def test_not_ready(self):
        with patch.object(gate,'read',return_value={'phase':'upstream'}) as read:
            with self.assertRaisesRegex(RuntimeError,'not released'):gate.approval()
            read.assert_called_once_with(gate.ROOT/'finish/state.json')


if __name__=='__main__':unittest.main()

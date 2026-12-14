"""Synthetic checks only. No files or datasets needed."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import iter38_transfer as m


class TestTransfer(unittest.TestCase):
    def test_stop_before_inputs(self):
        with patch.object(m,'read',return_value={'passed':False}) as read:
            self.assertIsNone(m.release())
            read.assert_called_once_with(m.LEARN/'report.json')

    def test_frozen_mix_and_missing(self):
        x=np.array([.50,.48,.30])
        pred=np.array([[.1,.6,.9],[.3,.1,1.]])
        # Third slot was not executable. It cannot win despite high volume scores.
        self.assertEqual(m.choose(x,pred,.25,[0,1],True),dict(kernel=0,ordered=1,shuffled=0))
        self.assertEqual(set(m.choose(x,pred,.01,[0,1],True).values()),{0})
        self.assertEqual(set(m.choose(x,pred,.99,[0,1],False).values()),{0})
        self.assertEqual(set(m.choose(x,pred,.99,[1],True).values()),{1})

    def test_dedup_and_retry(self):
        # The second query uses the first query's candidates in a different order.
        a=[dict(id=k,key=k) for k in 'abc']
        peers={'q':a,'r':a[::-1]}
        calls=[]
        def meshes(slots,indices):
            self.assertEqual(indices,[0,1,2])
            for j in indices:yield j,slots[j]['id']
        def retry(blob,mask):
            calls.append(blob)
            return 'mass',np.full((2,2,2),2) if blob=='b' else None
        fake=SimpleNamespace(N=2,meshes=meshes,retry=retry,
            measured=lambda blob,mask:(np.ones((2,2,2)),) if blob=='a' else None)
        with patch.dict('sys.modules',iter36_retry=fake):
            g,s=m.materials(['q','r'],peers,np.zeros((8,3,8192),dtype=np.uint8))
        self.assertEqual(calls,['b','c'])
        self.assertEqual(s,dict(distinct=3,retried_ok=1,missing_slots=2))
        np.testing.assert_array_equal(g[:,:,0,0,0],[[1,2,0],[0,2,1]])

    def test_joint_gate(self):
        primary=dict(new=.6,delta=.010,ci95=[.0001,.02])
        def accept(p=primary,control=.58,d=0,t=0):
            return m.passed(p,dict(new=control),[dict(delta=d)],t)
        self.assertTrue(accept())
        self.assertFalse(accept(dict(primary,delta=.00999)))
        self.assertFalse(accept(dict(primary,ci95=[0,.02])))
        self.assertFalse(accept(control=.6))
        self.assertFalse(accept(d=-.0001))
        self.assertFalse(accept(t=1))


if __name__=='__main__':unittest.main()

"""Non-data fixtures for the independent replay. No connection to a server."""
import unittest
from unittest.mock import patch

import iter24_audit as audit


class TestReplay(unittest.TestCase):
    def setUp(self):
        self.recs={f'neighbor{k}':dict(sha=str(k),reg=.8,value=.7,ok=True) for k in range(3)}
        self.old=dict(chosen='neighbor0',scores=self.recs)
        self.order=dict(valid={k:r['sha'] for k,r in self.recs.items()},
                        fill=dict(zip(self.recs,[.15,.5,.45])),matched=[.3,.5,.4],kernel=[.14,.35,.2])
        self.pose=dict(turn=4,source='1',ok=True,reg=.8-.015,value=.7+.011)

    def test_priority_and_strict_threshold(self):
        def replay(**fields):
            return audit.choice(self.old,{'extra0':dict(self.pose,**fields)},self.order)
        self.assertEqual(replay(),('extra0','pose'))
        for f in [dict(ok=False),dict(value=.7+.010),dict(reg=.8-.015001),dict(turn=0)]:
            self.assertEqual(replay(**f),('neighbor1','agreement'))
        self.assertEqual(replay(turn=0,source='new'),('extra0','pose'))

    def test_disagreement_and_small_range(self):
        def replay():
            return audit.choice(self.old,{},self.order)
        self.order['kernel']=[.2,.3,.5]
        self.assertEqual(replay(),('neighbor0','original'))
        self.order['kernel']=[.2,.5,.3]
        self.order['fill']['neighbor0']=.31
        self.assertEqual(replay(),('neighbor0','original'))
        self.order['valid']['neighbor1']='different'
        with self.assertRaises(AssertionError):replay()

    def test_blocked_before_completion(self):
        with patch.object(audit,'read',return_value=dict(phase='score')) as hook:
            with self.assertRaises(AssertionError):audit.audit()
            hook.assert_called_once_with(audit.NEW/'state.json')


if __name__=='__main__':unittest.main()

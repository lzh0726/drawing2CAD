"""Synthetic gate checks without model calls, reference data or a CAD worker."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

if os.name=='nt':
    with patch.dict(sys.modules,{'fcntl':Mock()}):
        import evo_search as e
else:
    import evo_search as e


def rec(code,score,sil):
    return dict(valid_single=True,code=code,structure=code,judge_score=score,sil=sil,
                views=[dict(score=score) for _ in range(8)],events=[])


class GateTests(unittest.TestCase):
    def test_filter_before_ranking(self):
        a=rec('a',.5,.9)
        b=rec('b',.6,.9-.04)
        c=rec('c',.99,.8599)
        pool=[a,b,c,dict(valid_single=False),dict(b,judge_score=.55)]
        self.assertEqual(e.pick(pool,.04),[b,a])
        self.assertEqual(e.pick(pool,.01),[a])
        self.assertEqual(e.pick([dict(valid_single=False)],.1),[])

    def test_tie(self):
        a,b=rec(' c ',.7,.8),rec('b',.7,.8)
        expected=sorted([a,b],key=lambda x:e.digest(x['code'].strip().encode()))
        for order in ([a,b],[b,a]):
            self.assertEqual(e.pick(order,.1),expected)

    def test_b_strict_boundaries(self):
        cur=rec('a',.8,.9)
        edge=rec('b',.8+.003,.9-.02)
        self.assertFalse(e.accept_b(cur,edge,.85))
        ok=dict(edge,judge_score=.804)
        self.assertTrue(e.accept_b(cur,ok,.85))
        self.assertFalse(e.accept_b(cur,dict(ok,sil=.879),.85))
        self.assertFalse(e.accept_b(cur,ok,.89))
        ok['views'][7]['score']=.8-.05
        self.assertFalse(e.accept_b(cur,ok,.85))

    def test_final_reselection_and_resume(self):
        with tempfile.TemporaryDirectory() as root:
            s=e.Search.__new__(e.Search)
            s.run=Path(root)
            s.tau_sil=.04
            row=dict(id='fixture')
            a=e.seal_case(s,'A',row,[rec('a',.7,.9),rec('b',.65,.87)])
            s.refine=Mock(side_effect=[(rec('c',.71,.89),[]),(rec('d',.8,.871),[])])
            b=e.seal_case(s,'B',row)
            self.assertEqual(b['code'],'c')
            self.assertEqual(s.refine.call_args.args[-1],a['sil']-.02)
            self.assertEqual(e.seal_case(s,'B',row),b)
            self.assertEqual(s.refine.call_count,2)

    def test_c_strict_gain_drift_and_budget(self):
        s=e.Search.__new__(e.Search)
        s.preamble=''
        first=rec('result = cq.Workplane().box(12,17,22).translate((11,12,13)).hole(7,9)',.7,.9)
        probes=[(.7+.002,.9),(.704,.9-.015),(.71,.88),(.71,.9-.015)]
        def inspect(row,item,allow_finish):
            score,sil=probes.pop(0) if probes else (.7,.9)
            return rec(item['code'],score,sil)
        s.inspect=Mock(side_effect=inspect)
        best,trials=s.tune({},first,.88)
        self.assertEqual([x['accepted'] for x in trials[:4]],[False,True,False,True])
        self.assertEqual(best['judge_score'],.71)
        self.assertEqual(len(trials),32)
        self.assertEqual(s.inspect.call_count,32)
        probes[:]=[(.8,.89)]
        best,_=s.tune({},first,.895)
        self.assertEqual(best['judge_score'],.7)


if __name__=='__main__':
    unittest.main()

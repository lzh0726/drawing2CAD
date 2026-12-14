import unittest
from unittest.mock import Mock

from balanced_c import tune


class BalancedTests(unittest.TestCase):
    def test_budget_coverage_and_fine_priority(self):
        search=Mock(preamble='height=99')
        first=dict(code='height=99\n\nresult=cq.Workplane().box(100,80,12).hole(7,9).translate((14,15,17))',
                   valid_single=True,judge_score=.7,sil=.9,operations=[{'prior':1}])
        def inspect(row,item,allow_finish):
            self.assertFalse(allow_finish)
            self.assertTrue(item['code'].startswith('height=99\n\n'))
            return {**item,'judge_score':.8 if '18.7)' in item['code'] else .7}
        search.inspect.side_effect=inspect
        best,trials=tune(search,{},first,.88)
        self.assertEqual(len(trials),search.inspect.call_count)
        self.assertEqual(len({t['code_sha256'] for t in trials}),32)
        self.assertEqual(len({t['parameter'] for t in trials[:28]}),8)
        self.assertEqual([t['parameter'] for t in trials[28:30]],['translate.vec.2']*2)
        self.assertIn('18.7)',best['code'])
        self.assertEqual(best['operations'][0],{'prior':1})

    def test_strict_gate_and_unchanged_filter(self):
        search=Mock(preamble='')
        first=dict(code='result=cq.Workplane().box(60,30,2)',valid_single=True,judge_score=.7,sil=.9)
        self.assertEqual(tune(search,{},first,.895)[1],[])
        search.inspect.assert_not_called()
        first['code']='result=cq.Workplane().circle(10)'
        scores=[(.702,.9),(.8,.894),(.8,.895)]
        def inspect(row,item,allow_finish):
            score,sil=scores.pop(0) if scores else (.7,.9)
            return {**item,'judge_score':score,'sil':sil}
        search.inspect.side_effect=inspect
        best,trials=tune(search,{},first,.895)
        self.assertEqual([t['accepted'] for t in trials[:3]],[False,False,True])
        self.assertEqual(best['judge_score'],.8)


if __name__=='__main__':
    unittest.main()

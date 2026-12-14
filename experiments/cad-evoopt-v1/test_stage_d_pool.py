"""Exercise training-only selection using synthetic scores and in-memory receipts."""
from collections import Counter
from pathlib import Path
import unittest
from unittest.mock import patch

import stage_d as d


def candidate(code,value,**fields):
    return dict({'source_response':code,'code':code,'value':value,'valid_single':True,
                 'truncated':False,'finish_reason':'stop'},**fields)


class SelectionTests(unittest.TestCase):
    def choose(self,winners,extras=None,prior=0.,need_anchors=True):
        stages={st:{'x':w} for st,w in zip(('B0','A','B','C'),winners,strict=True)}
        self.counts=Counter()
        self.calls=Counter()
        def metric(case,w):
            self.calls[w['code']]+=1
            return {'valid_single':True,d.NORM:w['value']}
        def receipt(case,w,initial,chunk):
            self.assertIs(initial,winners[0])
            return dict(w) if w.get('native',True) else None
        def cached(path):
            self.assertEqual(path.parent,Path('batch/A/x'))
            self.assertIsNotNone(extras)
            return extras[int(path.stem[1:])]
        def encode(item,proc):
            return (None if item.get('long') else {},{})
        with patch.multiple(d,geometry=metric,native=receipt,read=cached,encode=encode):
            chosen=d.select_batch(['x'],{'x':{}},stages,Path('batch'),{'x':prior},None,self.counts,
                                  need_anchors=need_anchors)
        return chosen.get('x')

    def test_intermediate_winner_and_anchor_symmetry(self):
        low=candidate('low',.69)
        best=candidate('best',.91)
        for i,stage in enumerate(('B0','A','B','C')):
            rows=[low]*4
            rows[i]=best
            rows[(i+1)%4]=candidate('second',.87)
            item,_,anchor=self.choose(rows)
            self.assertTrue(anchor)
            self.assertEqual(item['source_stage'],stage)
            self.assertEqual(item['training_score'],.91)
            self.assertEqual(self.calls,Counter(low=1,best=1,second=1))

    def test_no_false_independent_support(self):
        w=candidate('a',.8)
        for other in (candidate('b',.85,source_response='a'),candidate('a',.8,source_response='b'),
                      candidate('b',.92,truncated=True),candidate('c',.99,native=False)):
            self.assertFalse(self.choose([w,w,w,other],[w]*6)[2])
        self.assertTrue(self.choose([w]*4,prior=.8)[2])
        self.assertFalse(self.choose([candidate('b',.79)]*4,prior=.9)[2])

    def test_cached_support_keeps_the_selected_answer(self):
        w=candidate('winner',.80)
        other=candidate('witness',.94)
        item,_,anchor=self.choose([w]*4,[w]*5+[other])
        self.assertTrue(anchor)
        self.assertEqual((item['code'],item['source_stage'],item['training_score']),('winner','C',.80))
        self.assertEqual(self.calls,Counter(winner=1,witness=1))
        self.assertEqual(self.counts['anchors_from_cached_support'],1)
        self.assertEqual(self.counts['fallback_recovered'],0)

    def test_cached_support_requires_independent_native_high_score(self):
        w=candidate('a',.81)
        extras=[candidate('b',.9,source_response='a'),candidate('a',.81,source_response='b'),
                candidate('c',.92,truncated=True),candidate('d',.99,native=False),
                candidate('e',.79999),candidate('f',.99,valid_single=False)]
        self.assertFalse(self.choose([w]*4,extras)[2])
        self.assertEqual(self.counts['anchors_from_cached_support'],0)
        self.assertEqual(self.calls,Counter(a=1,d=1,e=1))

    def test_no_extra_scoring_when_anchor_quota_is_met(self):
        self.assertFalse(self.choose([candidate('a',.9)]*4,need_anchors=False)[2])
        self.assertEqual(self.calls,Counter(a=1))

    def test_cached_fallback_and_single_score_per_code(self):
        low=candidate('low',.69)
        missing=candidate('missing',.9,native=False)
        long=candidate('same',.70,long=True)
        short=candidate('same',.70,source_response='short')
        cut=candidate('cut',.98,finish_reason='length')
        extras=[low,missing,long,short,cut,candidate('bad',1.,valid_single=False)]
        item,_,anchor=self.choose([missing,low,cut,long],extras)
        self.assertFalse(anchor)
        self.assertEqual(item['source_stage'],'a3')
        self.assertEqual(self.calls,Counter(low=1,missing=1,same=1))
        self.assertEqual(self.counts,Counter(fallback_cases=1,fallback_recovered=1,
                                            over_length=1,missing_native_or_ambiguous=1))
        self.assertIsNone(self.choose([low]*4,[low]*6))
        self.assertEqual(self.calls,Counter(low=1))


if __name__=='__main__':
    unittest.main()

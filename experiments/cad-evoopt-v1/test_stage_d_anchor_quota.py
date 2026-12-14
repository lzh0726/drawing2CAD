"""Synthetic quota and cache-replay cases. No model, STEP or training data needed."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import unittest

import stage_d as d


def candidate(code, value, **changes):
    return dict({'code':code,'source_response':code,'value':value,'valid_single':True,
                 'truncated':False,'finish_reason':'stop'},**changes)


class AnchorQuota(unittest.TestCase):
    def assemble(self,n_anchor,n_core,extras=()):
        cases={str(i):{'id':str(i),'images':[]} for i in range(850)}
        self.reads=[]
        self.trained=[]
        self.result={}
        self.primary=0
        select=d.select_batch

        def staged(ids,*args,**kwargs):
            if kwargs.get('cached_anchors_only'):
                return select(ids,*args,**kwargs)
            found={}
            for i in ids:
                anchor=self.primary<n_anchor
                if self.primary<n_anchor+n_core:
                    found[i]=({'id':i,'training_score':.86 if anchor else .79,
                               'source_stage':'C'}, {'tokens':10},anchor)
                self.primary+=1
            return found

        def cached(path):
            self.assertEqual(self.primary,850)
            self.assertEqual(path.parent.parent.name,'A')
            self.reads.append(path)
            return extras[int(path.stem[1:])]

        def save(path,obj):
            if path.name=='prepared_train.json': self.result=obj

        with patch.multiple(d,training_pool=lambda:cases,prior_score=lambda r:0.,processor=lambda:None,
                            search=lambda *args:cases,select_batch=staged,save_json=save,file_sha=lambda p:'fake',
                            lines=lambda p,items:self.trained.extend(items) if p==d.TRAIN_FILE else None,
                            read=cached,geometry=self.metric,native=self.receipt,encode=self.encode):
            d.assemble()
        self.assertEqual(len(self.trained),len({r['id'] for r in self.trained}))
        self.assertEqual(Counter(r['type'] for r in self.trained),
                         Counter(anchor=self.result['anchors'],core=self.result['core']))

    @staticmethod
    def metric(case,w):
        return {'valid_single':True,d.NORM:w['value']}

    @staticmethod
    def receipt(case,w,initial,chunk):
        return {'id':case['id'],**w} if w.get('native',True) else None

    @staticmethod
    def encode(item,proc):
        return (None if item.get('long') else {},{'tokens':15})

    def test_surplus_to_core_without_replay(self):
        self.assemble(80,310)
        self.assertEqual((self.result['core'],self.result['anchors']),(320,70))
        self.assertEqual(self.result['screen']['surplus_anchors_to_core'],10)
        self.assertFalse(self.reads)

    def test_never_take_from_required_anchors(self):
        with self.assertRaisesRegex(RuntimeError,'Insufficient'):
            self.assemble(71,318)
        self.assertFalse(self.trained)
        self.assertFalse(self.reads)

    def test_upgrade_after_all_batches_only(self):
        self.assemble(69,321,[candidate('bad',.99,native=False),candidate('long',.98,long=True),
                              candidate('best',.91),candidate('witness',.8)]+[candidate('low',.79)]*2)
        self.assertEqual((self.result['core'],self.result['anchors']),(320,70))
        self.assertEqual(self.result['screen']['anchors_promoted_from_cache'],1)
        self.assertEqual(self.trained[-1]['code'],'best')
        self.assertEqual(self.result['usable'][-1]['tokens'],15)

    def test_cached_upgrade_requires_real_support(self):
        a=candidate('a',.8)
        extras=[a,candidate('a',.8,source_response='same_code'),candidate('b',.91,source_response='a'),
                candidate('long',.9,long=True),candidate('missing',.9,native=False),candidate('low',.799)]
        # Different source alone or different code alone does not corroborate a winner.
        def check(extra,prior):
            with patch.multiple(d,geometry=self.metric,native=self.receipt,encode=self.encode,
                                read=lambda path:extra[int(path.stem[1:])]):
                return d.select_batch(['x'],{'x':{'id':'x'}},{'B0':{'x':a}},Path('batch'),
                                      {'x':prior},None,Counter(),cached_anchors_only=True)
        for index in (1,2):
            group=list(extras)
            group[index]=a
            self.assertFalse(check(group,.799))
        self.assertTrue(check([a]*6,.80)['x'][2])


if __name__=='__main__':
    unittest.main()

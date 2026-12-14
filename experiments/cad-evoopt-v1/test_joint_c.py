import ast
import math
import unittest
from types import SimpleNamespace
import numpy as np
from joint_c import residual, tune


def record(code, loss):
    return dict(code=code,judge_score=1-loss,valid_single=True,sil=1.,
                views=[dict(sil=1.,aspect=1-loss/.55,edge=1.,shade=.5) for _ in range(8)])


class JointTest(unittest.TestCase):
    def test_reject_wrong_silhouette_and_invalid_candidates(self):
        first=record('result=cq.Workplane().box(60,30,2)',.12)
        def inspect(row,r,flag):
            return dict(record(r['code'],.01),sil=.97)
        s=SimpleNamespace(preamble='',weights=[.2,.55,.25,0],inspect=inspect)
        best,trials=tune(s,{},first,.975)
        self.assertTrue(trials)
        self.assertIs(first,best)
        self.assertLessEqual(len(trials),32)
        s.inspect=lambda *args:dict(valid_single=False,judge_score=None)
        self.assertIs(tune(s,{},first,.975)[0],first)

    def test_accepted_joint_move_and_loss_identity(self):
        def inspect(row,r,flag):
            box=ast.parse(r['code']).body[0].value
            a,b=[math.log(v.value/baseline) for v,baseline in zip(box.args,[60,30])]
            loss=(.2-.25*(a+b))**2+1.8**2*(a-b)**2
            v=record(r['code'],loss)
            for view in v['views']:
                view['aspect']=1-(.2-.25*(a+b))**2/.55
                view['edge']=1-1.8**2*(a-b)**2/.25
            return v
        s=SimpleNamespace(preamble='',weights=[.2,.55,.25,0],inspect=inspect)
        first=inspect({},dict(code='result=cq.Workplane().rect(60,30)'),False)
        self.assertAlmostEqual(np.linalg.norm(residual(first,s.weights))**2,1-first['judge_score'])
        best,trials=tune(s,{},first,.975)
        self.assertTrue(any(q['kind']=='joint' and q['accepted'] for q in trials))
        self.assertGreater(best['judge_score'],first['judge_score']+.002)

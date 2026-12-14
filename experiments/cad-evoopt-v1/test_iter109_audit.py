"""Synthetic rigid motion and protocol replay only. Does not open project data."""
import hashlib
import json
import unittest
from unittest.mock import patch

import numpy as np
import iter109_audit as audit


def sha(x):
    return hashlib.sha256(x.encode()).hexdigest()


def fixture():
    src = 'fixture'
    code = src+'\nresult = result.translate((6.0, 0.0, 0.0))'
    first = dict(dimensions=[4,6,8],center=[2,3,4],support=[0,0,0,4,6,8],com=[1,4,3],
                 area=120,volume=130,valid_single=True,topo=[8,12,6])
    second = dict(first,dimensions=[6.2,4,8],center=[3,2,4],support=[0,0,0,6,4,8],com=[2,1,3])
    item = dict(ok=True,source=sha('source'),turn=1,sha=sha(src))
    rigid = dict(source=item['source'],turn=1,sha=sha(code),matrix=[[0,-1,0],[1,0,0],[0,0,1]],
                 delta=[6,0,0],pair=[first,second])
    return dict(method='pose',extra=dict(extra0=item),after='extra0',rigid=rigid,sha=sha(code)),code


class TestRigid(unittest.TestCase):
    def test_turns(self):
        turns = [audit.rotation(k) for k in range(24)]
        self.assertEqual(len({r.tobytes() for r in turns}),24)
        for r in turns:
            self.assertEqual(np.linalg.det(r),1)
            np.testing.assert_array_equal(r.T@r,np.eye(3))

    def test_shift(self):
        audit.check_rigid(*fixture())

    def test_no_shift(self):
        rec,code = fixture()
        a,b = rec['rigid']['pair']
        a.update(center=[0,0,0],com=[-1,1,-1],support=[-2,-3,-4,2,3,4])
        b.update(center=[0,0,0],com=[-1,-1,-1],support=[-3,-2,-4,3,2,4])
        code = code.splitlines()[0]
        rec['sha'] = sha(code)
        rec['rigid'].update(delta=[0,0,0],sha=sha(code))
        audit.check_rigid(rec,code)

    def test_reject_measurement_changes(self):
        cases = dict(topo=[8,13,6],volume=130.002,area=120.002,com=[2,1,3.1],valid_single=False,
                     dimensions=[6,4,8],support=[0,0,0,6.002,4,8])
        for k,v in cases.items():
            rec,code = fixture()
            rec['rigid']['pair'][1][k] = v
            with self.subTest(k=k), self.assertRaises(AssertionError):
                audit.check_rigid(rec,code)

    def test_reject_wrong_pose(self):
        for k,v in dict(turn=5,matrix=np.eye(3),source='wrong',sha='wrong',delta=[6,0,1]).items():
            rec,code = fixture()
            rec['rigid'][k] = v
            with self.subTest(k=k), self.assertRaises(AssertionError):
                audit.check_rigid(rec,code)

    def test_restore_binding_on_failure(self):
        original = audit.original.NEW
        with patch.object(audit.original,'audit',side_effect=AssertionError), self.assertRaises(AssertionError):
            audit.audit()
        self.assertEqual(audit.original.NEW,original)

    def test_recovery_rebind_only(self):
        ids = [str(i) for i in range(500)]
        manifest = '\n'.join(json.dumps(dict(id=i)) for i in ids).encode()
        cache = sha(''.join(sha(i) for i in ids[:132]))
        parent = audit.PARENT
        protocol = dict(scripts={'old.py':'h'},rule='locked')
        rec = dict(parent=audit.PARENT_SHA,cache=cache,n=132)
        new = dict(protocol,recovery=rec)
        def read(path, expected=None):
            if path.name == 'protocol.json':
                return protocol if path.parent == parent else new
            if path.name == 'prediction_lock.json':
                return dict(sealed_sha256='sealed')
            if path.name == 'sealed.json':
                return dict(rows=[dict(id=i,blind_sha256=sha(i)) for i in ids])
            old = path.parent.parent == parent
            return dict(bind=dict(inputs=[audit.PARENT_SHA if old else 'protocol','asset']),
                        after='pose' if old else arm)
        from pathlib import Path
        with patch.object(audit,'read',side_effect=read), patch.object(audit,'data',return_value=manifest), \
             patch.object(audit,'digest',side_effect=lambda f:sha(f.stem)), patch.object(audit,'CACHE_SHA',cache), \
             patch.object(Path,'glob',return_value=[parent/'blind'/(i+'.json') for i in ids[:132]]):
            arm = 'pose'
            self.assertEqual(audit.recovery(dict(protocol='protocol')),0)
            arm = 'changed'
            with self.assertRaises(AssertionError):
                audit.recovery(dict(protocol='protocol'))


if __name__=='__main__':
    unittest.main()

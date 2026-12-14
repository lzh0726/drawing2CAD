"""Check cached B revision provenance with synthetic files only."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import reserve_b as audit
from reserve_b import revisions


class RevisionTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.chunk=Path(temp.name).resolve()
        self.sid='case01'
        self.folder=self.chunk/'B'/self.sid
        self.folder.mkdir(parents=True)
        self.events=[]

    def add(self,slot,code='same',retries=0,sid=None,**changes):
        private=self.chunk/'private_receipts'/(sid or self.sid)
        private.mkdir(parents=True,exist_ok=True)
        events=[]
        for i in range(retries+1):
            path=private/(slot+(f'_fix{i}' if i else '')+'.json')
            path.write_text('{}',encoding='utf8')
            events.append({'source_response':str(path)})
        self.events.extend(events)
        candidate=dict(valid_single=True,finish_reason='stop',truncated=False,
                       code=code,events=events,source_response=events[-1]['source_response'])
        candidate.update(changes)
        (self.folder/(slot+'.json')).write_text(json.dumps({'accepted':False,'candidate':candidate}),encoding='utf8')
        return candidate

    def collect(self,used=()):
        (self.folder/'winning.json').write_text(json.dumps({'all_events':self.events}),encoding='utf8')
        return list(revisions(self.chunk,self.sid,set(used)))

    def test_keeps_distinct_replies_with_same_code_including_retries(self):
        rows=[(slot,self.add(slot,retries=i)) for i,slot in enumerate(('b0_1','b0_2','b1_1'))]
        self.assertEqual(self.collect(),rows)

    def test_skips_used_invalid_and_unfinished(self):
        self.add('b0_1','  used\n')
        self.add('b0_2',valid_single=False)
        self.add('b1_1',truncated=True)
        self.add('b1_2',finish_reason='length')
        self.assertEqual(self.collect({'used'}),[])

    def test_other_case_even_if_listed(self):
        self.add('b0_1',sid='case02')
        with self.assertRaises(RuntimeError): self.collect()

    def test_unlisted_final_event(self):
        self.add('b0_1',retries=1)
        self.events.pop()
        with self.assertRaises(RuntimeError): self.collect()

    def test_reversed_event_order(self):
        self.add('b0_1',retries=2)
        self.events.reverse()
        with self.assertRaises(RuntimeError): self.collect()

    def test_source_must_match_final_event(self):
        first=self.chunk/'private_receipts'/self.sid/'b0_1.json'
        self.add('b0_1',retries=1,source_response=str(first))
        with self.assertRaises(RuntimeError): self.collect()

    def test_missing_receipt(self):
        row=self.add('b0_1')
        Path(row['source_response']).unlink()
        with self.assertRaises(RuntimeError): self.collect()

    def test_training_overlap_and_partial_batches_fail_before_tokenization(self):
        stamps={name:'h' for name in ('stage_d.py','native_contract.py','evo_search.py')}
        proof=dict(sha256=stamps,status='passed',intersections={},split_audit_sha256='h',
                   phase1_cases_sha256='h',sim_sha256='h',cases=48)
        def source(path):
            if path.name=='bench.jsonl':return [{'id':'c1'}]
            if path.name=='D_sim.jsonl':return [{'id':f'c{i}'} for i in range(650)]
            return [{'id':f'm{i}','split':'dev_mine'} for i in range(200)]
        with patch.multiple(audit,read=lambda path:proof,lines=source,digest=lambda path:'h'), \
                patch.object(audit.d,'processor') as processor:
            with self.assertRaisesRegex(RuntimeError,'Unexpected training pool'):
                audit.review(0)
            with self.assertRaisesRegex(RuntimeError,'Batch not yet screened'):
                audit.review(48)
            processor.assert_not_called()


if __name__=='__main__':
    unittest.main()

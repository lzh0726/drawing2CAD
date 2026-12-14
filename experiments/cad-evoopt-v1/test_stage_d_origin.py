"""Synthetic code provenance tests. No CAD execution or real model outputs."""
from pathlib import Path
import unittest
from unittest.mock import patch
import stage_d as d
from evo_geometry import dimensions, prescribe


class OriginTests(unittest.TestCase):
    def setUp(self):
        self.base='result = cq.Workplane().box(10, 10, 10)'
        self.chunk=Path('chunk')
        self.item=dict(code=self.base,source_response='a0',operations=[])

    def verify(self,code,preamble=''):
        d.verify_code_origin(self.item,code,preamble,self.chunk,'x')

    def test_unchanged(self):
        self.verify(self.base)
        with self.assertRaisesRegex(RuntimeError,'disagree'):
            self.verify(self.base.replace('10','11'))
        self.item['code']='# helpers\n\n'+self.base
        self.verify(self.base,'# helpers')

    def test_finish_requires_failure_evidence(self):
        self.item['operations']=[{'omitted_failed_finish':'fillet'}]
        raw=self.base+'.edges().fillet(3)'
        failure={'cad_lines':[1],'valid_single':False}
        with patch.object(d,'file_sha',return_value='worker'),patch.object(d,'read',return_value=failure):
            self.verify(raw)
            failure['valid_single']=True
            with self.assertRaisesRegex(RuntimeError,'finish removal'):
                self.verify(raw)

    def test_dimension_edit_bound_to_response_and_accepted_trial(self):
        _,v,tag=dimensions(self.base)[1]
        self.item.update(code=prescribe(self.base,{1:11.}),operations=[dict(old=v,new=11.,parameter=tag)])
        before={'winner':dict(code=self.base,source_response='a0')}
        trial={'accepted':True,'code_sha256':d.sha(self.item['code'])}
        after={'winner':dict(self.item),'parameter_trials':[trial]}
        with patch.object(d,'read',side_effect=lambda p:before if p.parts[1]=='B' else after):
            self.verify(self.base)
            before['winner']['source_response']='a1'
            with self.assertRaisesRegex(RuntimeError,'C source'): self.verify(self.base)
            before['winner']['source_response']='a0'
            trial['accepted']=False
            with self.assertRaisesRegex(RuntimeError,'C source'): self.verify(self.base)
            trial['accepted']=True
            self.item['operations'][0]['new']=9.
            with self.assertRaisesRegex(RuntimeError,'dimension edits'): self.verify(self.base)

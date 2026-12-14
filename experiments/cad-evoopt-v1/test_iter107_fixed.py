"""Synthetic 500-record sealing and precondition tests. Never opens a real evaluation item."""
import tempfile
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import iter107_fixed as m
import iter111_audit as audit
from bench_manifest import read, digest


def expect_failure(fn):
    try:fn()
    except AssertionError:return
    raise AssertionError('Expected rejection')


def check():
    text='result = 1'
    block='\x60'*3
    wrapped=block+'python\n'+text+'\n'+block
    assert m.extract(wrapped)==m.extract(text)==text
    assert m.extract(wrapped+'\n'+wrapped)==wrapped+'\n'+wrapped
    assert m.extract('')==''
    with patch.object(audit,'audit',return_value=dict(target=False,n=500,candidate=.699999)),patch.object(m,'check_assets') as verify:
        expect_failure(m.run)
        verify.assert_not_called()
    with tempfile.TemporaryDirectory() as temp,patch.object(m,'O',Path(temp)):
        m.pin(m.O/'protocol.json',dict(n=500))
        key=digest(m.O/'protocol.json')
        cases=[dict(id=f'synthetic_{i:03d}') for i in range(500)]
        for i,r in enumerate(cases):
            value=SimpleNamespace(text=wrapped,token_ids=[1,2],finish_reason='length' if i==0 else 'stop')
            out=SimpleNamespace(outputs=[value],finished=True,prompt_token_ids=[0]*584)
            m.pin(m.O/'responses'/(r['id']+'.json'),m.record(r['id'],out,key))
        out.prompt_token_ids.pop()
        expect_failure(lambda:m.record('short',out,key))
        expect_failure(lambda:m.seal(cases[:-1],key))
        expect_failure(lambda:m.seal(cases,'wrong'))
        assert not (m.O/'prediction_lock.json').exists()
        m.seal(cases,key)
        rows=read(m.O/'C/sealed.json')['rows']
        assert len(rows)==500 and sum(v['truncated'] for v in rows)==1
        assert all(v['code']==text and v['any_truncated']==v['truncated'] for v in rows)
        assert read(m.O/'prediction_lock.json')['sealed_sha256']==digest(m.O/'C/sealed.json')
        m.seal(cases,key)


if __name__=='__main__':check()

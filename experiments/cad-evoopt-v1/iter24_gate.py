"""Verify the locked 512+60 decision before opening any formal evaluation assets."""
from pathlib import Path
from bench_manifest import read,digest
from iter20_abc import ROOT,PROTOCOL,check
from iter20_score import PRIOR,compare
import iter20_geometry as geo


def qualify(fresh,existing,report):
    if len(fresh)!=512 or len(existing)!=60 or not fresh.keys().isdisjoint(existing):
        raise ValueError('Confirmation populations')
    one=compare(fresh)
    pooled=compare({**existing,**fresh})
    if not (one['passed'] and pooled['passed'] and report['passed'] and report['fresh_passed']):
        raise ValueError('No confirmation')
    if (report['n'],report['metrics'],report['timeouts'],report['pooled'])!=(512,one['metrics'],one['timeouts'],pooled):
        raise ValueError('Recomputed confirmation differs')


def approval():
    if not __debug__:raise RuntimeError('Assertions required')
    done=read(ROOT/'finish/state.json')
    if done.get('phase')!='completed' or done.get('qualified') is not True:
        raise RuntimeError('Confirmation not released')
    assert digest(ROOT/'protocol.json')==PROTOCOL
    cfg=read(ROOT/'protocol.json')
    assert all(digest(Path(k))==h for k,h in cfg['implementation'].items())
    for folder in ('score','select','neighbors','geometry'):
        d=ROOT/folder
        r=read(d/'report.json')
        assert r['status']=='completed' and r['n']==512 and r['protocol']==digest(d/'protocol.json')
        lock=read(d/'protocol.json')
        for key,val in lock['scripts'].items():
            name=key if key.endswith('.py') else key+'.py'
            assert digest(Path(name))==val
        assert r['seal']==digest((ROOT/'select' if folder=='score' else d)/'sealed.json')
    ids,_=check()
    assert read(ROOT/'geometry/protocol.json')==geo.protocol()
    s=ROOT/'score'
    r=read(s/'report.json')
    assert digest(s/'report.json')==done['summary'] and r['pairs']==digest(s/'paired.json')
    seal=read(ROOT/'select/sealed.json')
    assert seal['protocol']==digest(ROOT/'select/protocol.json')
    assert len(seal['rows'])==512 and {t['id'] for t in seal['rows']}==ids
    assert all(t['sha']==digest(ROOT/'select/blind'/(t['id']+'.json')) for t in seal['rows'])
    if (ROOT/'measurement_recovery').exists():
        from iter20_recovery import verify_record
        verify_record()
    assert cfg['old_validation']==digest(PRIOR/'report.json')
    earlier=read(PRIOR/'report.json')
    assert earlier['scoring']==r['scoring'] and earlier['pairs']==digest(PRIOR/'paired.json')
    fresh=read(s/'paired.json')
    assert ids==fresh.keys()
    qualify(fresh,read(PRIOR/'paired.json'),r)
    return done['summary']

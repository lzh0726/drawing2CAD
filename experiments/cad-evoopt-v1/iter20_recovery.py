"""Manual retry only after the one known missing-measurement assertion. No reference STEP access."""
import fcntl,os
from pathlib import Path
from bench_manifest import digest,read
from iter2_joint import pin
import iter20_select as selector
import iter20_measurement_order as supplement

ROOT=selector.ROOT
F=ROOT/'finish'
S=selector.OUT
REC=ROOT/'measurement_recovery'
PLAN=F/'inputs_1432870.json'
ORIGINAL='1393479083818a87a18baa9d8146c3eca6aacc0b38c56545e786841e8899c50f'
ORDER='d52f055d8938619513cc5d6b40d653137dbe4c39a5d401de312f518c9ebe5cc1'


def verify_failure():
    st=read(F/'state.json')
    if (st.get('phase'),st.get('at_stage'),st.get('pid'))!=('attention_required','select',1432870):
        raise RuntimeError('No matching selection failure')
    sel=read(S/'state.json')
    assert sel['phase']=='attention_required'
    for job in [st,sel]:
        stat=Path('/proc')/str(job['pid'])/'stat'
        if stat.exists():
            fields=stat.read_text().rsplit(')',1)[1].split()
            assert fields[0] in ('Z','X') or fields[19]!=str(job['start_ticks'])
    assert not (S/'report.json').exists() and not (S/'sealed.json').exists() and not (ROOT/'score').exists()
    log=ROOT.parent/'iter20_finish.log'
    tail=log.read_bytes()[-12500:]
    assert b'iter20_geometry.py", line 56, in choose' in tail
    assert b"assert winner in valid and all(t in order['valid'] for t in valid)" in tail
    assert b'AssertionError' in tail and digest(PLAN)==ORIGINAL
    assert all(digest(Path(k))==v for k,v in read(PLAN)['scripts'].items())
    for name in ('predict','geometry','neighbors'):
        r=read(ROOT/name/'report.json')
        assert r['status']=='completed' and r['n']==512
    return dict(finish=digest(F/'state.json'),select=digest(S/'state.json'),log=digest(log))


def verified_orders(old):
    assert digest(supplement.OUT/'report.json')==ORDER
    orders=supplement.completed_orders(old)
    i,k,_,_,_,h,_,_=supplement.measure.inputs()
    assert [j for j in old if old[j]!=orders[j]]==[i]
    path=selector.NEIGH/'blind'/(i+'.json')
    assert digest(path)==h
    row=read(path)
    ok={a for a,r in row['original'].items() if r['ok']}
    assert len(ok)==3 and ok-set(old[i]['valid'])=={k} and ok==orders[i]['valid'].keys()
    assert all(selector.geo.choose(orders[i],a,row['original'])==a for a in ok)
    assert orders[i]['choice'] is None
    return i,orders


def verify_record():
    start=read(REC/'start.json')
    saved=read(REC/'done.json')
    assert start['plan']==ORIGINAL==digest(PLAN) and start['order']==ORDER
    assert start['script']==digest(Path(__file__)) and saved['start']==digest(REC/'start.json')
    assert saved['seal']==digest(S/'sealed.json')==read(S/'report.json')['seal']
    assert all(digest(S/'blind'/name)==v for name,v in start['previous'].items())
    i,orders=verified_orders(selector.geo.load())
    case=read(S/'blind'/(i+'.json'))
    assert case['before'].startswith('neighbor') and case['before']==case['after'] and case['method']=='original'
    assert case['original']==case['combined']
    item=read(selector.NEIGH/'blind'/(i+'.json'))
    keys=['base']+(['joint'] if 'joint' in case['scores'] else [])+list(selector.geo.KEYS)
    scores={k:case['scores'][k] for k in keys}
    assert selector.select(scores,item['extra'],orders[i])==(case['before'],case['after'],case['method'])


def retry():
    # Refuse active runs before creating any files.
    evidence=verify_failure()
    assert not (REC/'start.json').exists() and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    with (F/'lock').open('r') as f,(S/'lock').open('r') as s:
        for lock in (f,s):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert evidence==verify_failure()
        original=selector.geo.load
        i,orders=verified_orders(original())
        existing={p.name:digest(p) for p in (S/'blind').glob('*.json')}
        assert i+'.json' not in existing
        pin(REC/'start.json',dict(plan=ORIGINAL,order=ORDER,evidence=evidence,script=digest(Path(__file__)),previous=existing))
        try:
            selector.geo.load=lambda:verified_orders(original())[1]
            selector.run()
        finally:
            selector.geo.load=original
        assert verified_orders(original())[1]==orders
        pin(REC/'done.json',dict(start=digest(REC/'start.json'),seal=digest(S/'sealed.json')))
        verify_record()
        selector.state('completed',n=512)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(12)
    retry()

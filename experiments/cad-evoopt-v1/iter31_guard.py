"""Development replay only: does guarding large material-fraction changes prevent filling cavities?"""
import fcntl,os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from iter29_dev import inputs,cp,read,digest,pin,sha,NORM,RAW,SCALE,FIELDS,summary,I,OUT as BEFORE

CIRCLES=I/'prism_circle'
OUT=I/'prism_guard'


def shortlist(folder):
    report=read(folder/'report.json')
    assert report['status']=='completed' and digest(folder/'sealed.json')==report['seal']
    if folder==BEFORE:
        assert not report['dev']['timeouts'] and not report['mine']['timeouts']
    else:
        assert not report['timeouts']
    candidates={}
    for i,h in read(folder/'sealed.json')['rows'].items():
        p=folder/'blind'/(i+'.json')
        assert digest(p)==h
        b=read(p)
        if b.get('selected'):
            assert b['status']=='usable' and sha(b['code'])==b['after']['sha']
            candidates[i]=b
    return candidates


def run():
    _,source,mine,dev,_=inputs()
    rows,extra=shortlist(BEFORE),shortlist(CIRCLES)
    assert rows.keys().isdisjoint(extra)
    rows.update(extra)
    pin(OUT/'protocol.json',dict(scope='Post hoc Dev60 and Mine200 only. No validation release.',
        change='Keep original if material fraction differs by >=0.20, as in round 18.',
        parents=[digest(f/'report.json') for f in (BEFORE,CIRCLES)],script=digest(Path(__file__))))
    cp.OUT=OUT
    bridge=cp.sandbox()
    def fill(code):
        r=bridge.sandbox_run(dict(exec_render=True,code=code,render_views=False,audit_projection=True,cand_timeout=90),timeout=130)
        assert r.get('ok') and r['report']['valid_single']
        return float(r['report']['volume']/np.prod(r['report']['dimensions']))
    def one(i):
        path=OUT/'blind'/(i+'.json')
        b=rows[i]
        assert b['before']['sha']==sha(source[i])
        if not path.is_file():
            u,v=fill(source[i]),fill(b['code'])
            pin(path,dict(old=u,new=v,keep=abs(u-v)>=.20))
        return i,read(path)
    with ThreadPoolExecutor(4) as pool:picks=dict(pool.map(one,sorted(rows)))
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),picks=picks))
    assert digest(CIRCLES/'paired.json')==read(CIRCLES/'report.json')['pairs']
    pairs=read(CIRCLES/'paired.json')
    def analyze(ids):
        def col(k,a):return np.array([pairs[i][a][k] for i in ids],float)
        keep=np.array([i in picks and picks[i]['keep'] for i in ids])
        values={f:summary(col(f,'base'),np.where(keep,col(f,'base'),col(f,'new'))) for f in FIELDS}
        d=col(NORM,'new')-col(NORM,'base')
        assert all(i in picks or abs(q)<1.e-6 for i,q in zip(ids,d))
        return dict(n=len(ids),blocked=int(keep.sum()),declines_prevented=int(((d<0)&keep).sum()),
            gains_lost=int(((d>0)&keep).sum()),delta_vs_unguarded=float(-d[keep].sum()/len(ids)),metrics=values)
    pin(OUT/'report.json',dict(status='completed',posthoc=True,release=False,dev=analyze(dev),mine=analyze(mine),
        protocol=digest(OUT/'protocol.json'),seal=digest(OUT/'sealed.json'),pairs=digest(CIRCLES/'paired.json')))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()

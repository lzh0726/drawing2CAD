"""Paired, post-hoc error decomposition on development and training artifacts only."""
from pathlib import Path
import numpy as np
from bench_manifest import read, digest, RUN
from iter2_joint import pin, NORM
from iter9_selective import summary

ROOT=RUN/'iteration2'
OUT=ROOT/'axis_and_support_audit'


def check(folder):
    s=read(folder/'report.json')
    for k,f in [('pairs','paired.json'),('seal','sealed.json'),('protocol','protocol.json')]:
        assert s[k]==digest(folder/f)
    return s,read(folder/'paired.json'),read(folder/'sealed.json')


def pose():
    root=ROOT/'axis_dev'
    r,rows,seal=check(root)
    assert len(rows)==len(seal['rows'])==60
    ids=sorted(rows)
    new_types=['same_upright','flip','other_axis']
    first=np.array([rows[i]['old'][NORM] for i in ids])
    final=np.array([rows[i]['new'][NORM] for i in ids])
    best=np.array([rows[i]['before'] for i in ids])
    limit=np.array([rows[i]['upper'] for i in ids])
    assert abs(np.mean(first)-r['metrics'][NORM]['old'])<1.e-9
    trials={k:dict(n=0,valid=0,selected=0,novel=0) for k in new_types}
    winner={e['id']:e['hash'] for e in seal['rows']}
    for i in ids:
        p=root/'blind'/(i+'.json')
        assert digest(p)==winner[i]
        doc=read(p)
        for k,ans in doc['candidates'].items():
            t=ans['turn']
            h=trials[new_types[int(t>=4)+int(t>=8)]]
            h['n']+=1
            h['valid']+=int(ans['ok'])
            h['selected']+=int(k==doc['selected'])
            h['novel']+=int(ans['novel'])
    assert sum(v['selected'] for v in trials.values())==r['switches']
    assert np.all(limit>=best-1.e-6) and np.all(best>=first-1.e-6) and np.all(limit>=final-1.e-6)
    return dict(trials=trials,source=digest(root/'report.json'),
        net_regret=float(np.mean(limit-final)),previous_regret=float(np.mean(best-first)),
        missed_gain_010=int(sum((limit-best>=.10)&(final<=best+1.e-6))),
        new_potential_010=int(sum(limit-best>=.10)),captured_above_old_ceiling=int(sum(final>best+1.e-6)),
        above70={k:int(sum(v>=.7)) for k,v in [('prior',first),('selected',final),('before_best',best),('new_best',limit)]},
        best_still_below_50=int(sum(limit<.5)),bad_select=int(sum(limit-final>=.1)))


def support():
    d=ROOT/'support_train'
    r,values,lock=check(d)
    v=np.asarray(values)
    assert v.shape==(160,3,2) and r['n']==160
    clean=(v[:,:,1].max(1)<=.005*96**2)
    a,b,c=v[:,:,0].T
    dist=np.max(np.abs(np.array([row['scale'] for row in lock['choices']])-1),axis=1)
    groups={}
    for label,m in [('all',np.ones(len(a),bool)),('consistent_rays',clean),('small',dist<=.10),('large',dist>.10)]:
        if not m.any():continue
        groups[label]=dict(fitted=summary(a[m],b[m]),known_box=summary(a[m],c[m]),
           both_increased=int(((b[m]-a[m]>.01)&(c[m]-a[m]>.01)).sum()),
           missed=int(((b[m]-a[m]<=0)&(c[m]-a[m]>.05)).sum()))
    return dict(source=digest(d/'report.json'),groups=groups)


if __name__=='__main__':
    import os
    os.umask(0o077)
    pin(OUT/'report.json',dict(script=digest(Path(__file__)),pose=pose(),support=support(),
        scope='Exploratory only. Unmodified thresholds and all-sample primary results.'))

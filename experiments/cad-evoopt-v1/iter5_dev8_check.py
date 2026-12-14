"""Separate expansion of candidate quality from changes in blind selection on Dev60."""
from bench_manifest import read, digest, MAN, lines
from iter2_bank import OUT as B,I,NORM,FIELDS,select
from iter2_joint import pin
import numpy as np

D=I/'dev8'
OLD=B/'dev'
audit=read(I/'dev8_prior_audit/report.json')
assert digest(OLD/'paired.json')==audit['paired'] and audit['timeouts']==0
prior={v['id']:v for v in read(OLD/'paired.json')}
history={v['id']:v['sha'] for v in read(OLD/'sealed.json')}
refs={q['id']:q for q in lines(MAN/'bench_refs.jsonl') if q['split']=='dev'}
report=read(D/'report.json')
assert report['seal']==digest(D/'sealed.json') and report['scorer']==audit['scorer']
cases={}
count=0
for record in read(D/'sealed.json'):
    i=record['id']
    path=D/'blind'/(i+'.json')
    src=OLD/'blind'/(i+'.json')
    assert digest(path)==record['sha'] and digest(src)==history[i]
    r=read(path)
    old=read(src)
    scores=prior[i]['metrics'].copy()
    vals=old['visual']
    w3=r['old']
    assert w3==prior[i]['arm']==select(vals,['joint','neighbor0','neighbor1','neighbor2'])
    w8=select({**vals,**r['added']},['joint','neighbor0','neighbor1','neighbor2',*sorted(r['added'])])
    assert w8==r['winner']
    top3=max(v[NORM] for v in scores.values())
    for k,entry in r['added'].items():
        if not entry['ok']:continue
        m=read(D/'scores'/(i+'_'+k+'.json'))
        assert m['scoring_implementation']==audit['scorer'] and m['code_sha256']==entry['sha']
        assert m['step_sha256']==refs[i]['step_sha256'] and not m['scoring_timeout']
        scores[k]=m
        count+=1
    top8=max(v[NORM] for v in scores.values())
    a,b=scores[w3][NORM],scores[w8][NORM]
    cases[i]=dict(a=a,b=b,delta=b-a,upper3=top3,upper8=top8,arm3=w3,arm8=w8)
assert len(cases)==report['n']==60 and count==report['scored']==290
for k,f in [('k3','a'),('k8','b'),('oracle3','upper3'),('oracle8','upper8')]:
    assert abs(np.mean([r[f] for r in cases.values()])-report['methods'][k]['mean'][NORM])<1.e-10
changed=[v for v in cases.values() if v['arm3']!=v['arm8']]
up=[v for v in cases.values() if v['upper8']-v['upper3']>1.e-6]
stats=dict(queries=len(cases),new_checked=count,total_checked=audit['prior_valid']+count,changed=len(changed),
      picked_change=float(np.mean([v['delta'] for v in cases.values()])),
      large_hurt=sum(v['delta']<-.1 for v in changed),ceiling_raised=len(up),
      big_ceiling_gain=sum(v['upper8']-v['upper3']>.1 for v in up),
      captured=sum(v['b']>=v['upper8']-1.e-6 for v in up),original_digest=digest(D/'report.json'))
pin(I/'dev8_check/report.json',stats)
print(stats)

"""Effect of independently thinning training-render groups. No use of validation/test assets."""
from itertools import product
from pathlib import Path
import os, numpy as np
from bench_manifest import lines, digest, read, SIM, MAN, RUN
from iter8_material import I, SRC, DEV, training_code, ix
from iter2_joint import NORM, BASE, sha, pin
from iter9_selective import summary

OUT=I/'library_marginal'
MORE=I/'dev8'
FP=read(BASE/'metrics/C.json')['scoring_implementation']


def interval(values,p):
    assert len(values) and 0<p<=1
    probs=p*(1.-p)**np.arange(len(values))
    residual=(1.-p)**len(values)
    lower=float(probs@values)
    assert abs(probs.sum()+residual-1)<1.e-12
    return lower,lower+residual


def test():
    for p in (.5,.75,.875,1.):
        for y in ([.6],[.5,.9,.4],[1,0,.5,.6,.7]):
            bounds=interval(y,p)
            for rest in (0,1):
                e=sum(p**sum(x)*(1-p)**x.count(0)*next((v for f,v in zip(x,y) if f),rest)
                      for x in product((0,1),repeat=len(y)))
                assert abs(bounds[rest]-e)<1.e-12


def verify():
    for src in (SRC,DEV,MORE):
        r=read(src/'report.json')
        config=src.parent if src==DEV else src
        assert r['seal']==digest(src/'sealed.json') and r['protocol']==digest(config/'protocol.json')
    audit=read(SIM/'split_audit.json')
    assert audit['status']=='passed' and not any(audit['intersections'].values())
    assert digest(SIM/'phase1_cases.jsonl')==audit['phase1_cases_sha256']
    assert digest(ix.PARENT)==audit['pool_candidates_sha256']
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    assert read(SRC/'report.json')['scoring']==read(MORE/'report.json')['scorer']==FP
    assert not read(SRC/'report.json')['timeouts'] and not read(MORE/'report.json')['timeouts']
    prev=read(I/'dev8_prior_audit/report.json')
    assert not prev['timeouts'] and prev['scorer']==FP and prev['paired']==digest(DEV/'paired.json')
    assert digest(DEV/'shortlist.json')==read(MORE/'protocol.json')['shortlist']


def get(src):
    manifest={r['id']:r['sha'] for r in read(src/'sealed.json')}
    neighbors=read(src/'admitted.json')['neighbors']
    if src==SRC:
        refs={r['id']:r['step_sha256'] for r in lines(SIM/'phase1_cases.jsonl') if r['split']=='dev_mine'}
    else:
        refs={r['id']:r['step_sha256'] for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
        more={r['id']:r['sha'] for r in read(MORE/'sealed.json')}
        shortlist=read(DEV/'shortlist.json')
        initial={r['id']:r['metrics'] for r in read(DEV/'paired.json')}
    assert set(refs)==set(manifest)==set(neighbors)
    result={}
    for i in sorted(manifest):
        file=src/'blind'/(i+'.json')
        assert digest(file)==manifest[i]
        row=read(file)
        opts=neighbors[i]
        if src==SRC:
            assert row['lock']==digest(src/'admitted.json')
        else:
            ext=MORE/'blind'/(i+'.json')
            assert digest(ext)==more[i]
            added=read(ext)['added']
            opts=[r for r in shortlist[i]['options'] if read(ix.CACHE/'neighbors'/r['id']/'checked.json')['status']=='valid']
            assert opts[:3]==neighbors[i] and len(opts)==3+len(added)
        assert len(set(a['key'] for a in opts))==len(opts)
        assert all(x['sim']>=y['sim'] for x,y in zip(opts,opts[1:]))
        scores=[]
        for j,a in enumerate(opts):
            name='neighbor'+str(j)
            code=training_code(a)
            pred=row['candidates'][j] if src==SRC else (row['visual'] if j<3 else added)[name]
            assert sha(code)==pred['sha']
            if not pred['ok']:continue
            if src==SRC:
                s=read(src/'scores'/(sha(refs[i]+FP+code)+'.json'))
                assert not s['timeout']
            elif j<3:
                s=initial[i][name]
            else:
                s=read(MORE/'scores'/(i+'_'+name+'.json'))
                assert s['code_sha256']==pred['sha'] and s['step_sha256']==refs[i] and s['scoring_implementation']==FP
                assert not s['scoring_timeout']
            assert 0<=s[NORM]<=1.000001
            scores.append(min(s[NORM],1.))
        assert scores
        result[i]=scores
    if src==SRC:
        assert len(result)==200 and sum(map(len,result.values()))==593
        assert abs(np.mean([v[0] for v in result.values()])-read(src/'report.json')['methods']['first']['mean'][NORM])<1.e-9
    else:assert len(result)==60 and sum(map(len,result.values()))==179+290
    return result


def estimate(data):
    full=np.array([t[0] for t in data.values()])
    out=dict(n=len(data),observed=sum(map(len,data.values())),mean=float(full.mean()))
    for p in (.875,.75,.5):
        lo,hi=np.array([interval(x,p) for x in data.values()]).T
        s=summary(hi,full)
        out[str(p)]=dict(gain_bounds=[s['delta'],float((full-lo).mean())],unobserved_mass=float((hi-lo).mean()),
                          lower_gain_ci95=s['ci95'])
    return out


if __name__=='__main__':
    os.umask(0o077)
    test()
    verify()
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),primary=.875,additional=[.75,.5],seed=42,scoring=FP,
       gate='lower gain >=.003 and positive paired lower95 for mine. Positive lower gain for dev.',
       reports={src.name:digest(src/'report.json') for src in (SRC,DEV,MORE)}))
    a,b=get(SRC),get(DEV)
    assert not set(a).intersection(b)
    mine,dev=estimate(a),estimate(b)
    m=mine['0.875']
    passed=m['gain_bounds'][0]>=.003 and m['lower_gain_ci95'][0]>0 and dev['0.875']['gain_bounds'][0]>0
    pin(OUT/'paired.json',dict(dev= b,mine=a))
    pin(OUT/'report.json',dict(mine=mine,dev=dev,passed=passed,protocol=digest(OUT/'protocol.json'),
           pairs=digest(OUT/'paired.json')))
    print(mine,dev,passed)

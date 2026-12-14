"""Paired image-only selection. Keep the original ABC+bank80 arm unchanged."""
import fcntl,os,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from bench_manifest import digest,read,publish,lines
from iter2_joint import pin,sha
from iter2_bank import visual,cp,training_code
from iter3_final_bank import choose as incumbent
from iter11_occt import choose as pose_choice
from iter11_pose import transform,rotation
from iter11_datum import frame,offset
from joint_c import tune
from evo_search import Search
import iter20_abc as abc
import iter20_geometry as geo

ROOT=abc.ROOT
OUT=ROOT/'select'
NEIGH=ROOT/'neighbors'


def state(phase,**info):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**info))


def validate():
    ids,protocol=abc.check()
    report=read(abc.OUT/'report.json')
    assert report['n']==512 and report['status']=='completed'
    assert report['policy']==digest(abc.OUT/'policy.json')
    assert read(abc.OUT/'policy.json')['protocol']==abc.PROTOCOL
    for s in 'ABC':
        assert abc.sealed(s,ids,protocol)
        assert report['sealed'][s]==digest(abc.OUT/s/'sealed.json')
    a=read(NEIGH/'report.json')
    assert a['status']=='completed' and a['n']==len(ids)
    assert a['seal']==digest(NEIGH/'sealed.json') and a['protocol']==digest(NEIGH/'protocol.json')
    plan=read(NEIGH/'protocol.json')
    assert plan['policy']==abc.PROTOCOL and plan['data']==digest(abc.DATA/'report.json')
    assert all(digest(Path(k+'.py'))==v for k,v in plan['scripts'].items())
    stamp=read(NEIGH/'sealed.json')
    assert stamp['admission']==digest(NEIGH/'admission.json')
    admission=read(NEIGH/'admission.json')
    assert admission['protocol']==a['protocol']
    for key in ('original','rotated'):
        assert admission[key]==digest(NEIGH/key/'admitted.json')
        entry=read(NEIGH/key/'admitted.json')
        assert entry['verdicts'].get('probe_error',0)==0
        assert all(len(v)==3 for v in entry['neighbors'].values())
    assert len(stamp['rows'])==512 and ids=={q['id'] for q in stamp['rows']}
    scripts=['iter20_select','iter20_abc','iter20_geometry','iter20_neighbors','iter3_final_bank',
        'iter2_joint','iter2_bank','iter11_datum','iter11_occt','iter11_pose','joint_c','size_slots','evo_search']
    pin(OUT/'protocol.json',dict(protocol=abc.PROTOCOL,n=512,data=digest(abc.DATA/'report.json'),
        predict=digest(abc.OUT/'report.json'),neighbors=digest(NEIGH/'report.json'),
        geometry=digest(ROOT/'geometry/sealed.json'),scripts={p+'.py':digest(Path(p+'.py')) for p in scripts},
        rule=read(ROOT/'protocol.json')['rule'],fallback='If there is no valid incumbent keep both invalid.'))
    return {q['id']:q['sha'] for q in stamp['rows']}


def datum(bridge,entry,record):
    src=training_code(entry)
    k=entry['turn']
    code=transform(src,k) if k else src
    assert record['source']==sha(src) and record['turn']==k and record['sha']==sha(code)
    dims,center,v=frame(bridge,src)
    delta,_=offset(k,dims,center)
    if np.linalg.norm(delta)>=1.e-6*dims.max():
        code+='\nresult = result.translate('+repr(tuple(delta.tolist()))+')'
    length,bbox,vol=frame(bridge,code)
    assert np.allclose(length,abs(rotation(k))@dims,rtol=1.e-5,atol=1.e-5)
    assert np.allclose(bbox,rotation(k)@center+delta,atol=1.e-5*dims.max()) and np.isclose(v,vol,rtol=1.e-6)
    return code


def select(scores,extra,order):
    before=incumbent(scores)
    if not scores[before]['ok']:return before,before,'original'
    known={v['sha'] for v in scores.values()}
    eligible={k:v for k,v in extra.items() if v['turn']!=0 or v['source'] not in known}
    p=pose_choice(scores[before],eligible)
    if p!='prior':return before,p,'pose'
    neighbors={k:v for k,v in scores.items() if k.startswith('neighbor')}
    after=geo.choose(order,before,neighbors) if before.startswith('neighbor') else before
    assert scores[after]['ok']
    return before,after,'original' if after==before else 'agreement'


def answer(code,ok):
    text=code if ok else ''
    return dict(code=text,sha=sha(text),valid_single=bool(ok))


def run():
    orders=geo.load()
    hashes=validate()
    rows=lines(abc.MANIFEST)
    original,rotated=[read(NEIGH/k/'admitted.json')['neighbors'] for k in ('original','rotated')]
    assert hashes.keys()==original.keys()==rotated.keys()==orders.keys()
    b,c=[{q['id']:q for q in read(abc.OUT/s/'sealed.json')['rows']} for s in 'BC']
    policy=digest(OUT/'protocol.json')
    j=read(abc.driver.JUDGE)
    search=Search(SimpleNamespace(model=abc.driver.MODEL,run=OUT),j['weights'],j['tau_sil'])
    search.render_cache=search.render_cache/'confirm512_joint'
    bridge=cp.sandbox()

    def one(row):
        i=row['id']
        path=OUT/'blind'/(i+'.json')
        cached=NEIGH/'blind'/(i+'.json')
        assert digest(cached)==hashes[i]
        item=read(cached)
        assert item['id']==i
        src=abc.OUT/'B'/i/'winning.json'
        source=read(src)
        assert source['winner']['id']==i and source['winner']['code']==b[i]['code']
        bind=dict(protocol=policy,neighbors=hashes[i],b=digest(src),c=sha(c[i]['code'] or ''))
        if not path.exists():
            codes={'base':c[i]['code'] or ''}
            trials=[]
            if b[i]['valid_single']:
                win,trials=tune(search,row,source['winner'],source['sil_floor'])
                assert win['valid_single'] and len(trials)<=32
                codes['joint']=win['code']
            scores={k:visual(bridge,row,v) if v else dict(ok=False,sha=sha('')) for k,v in codes.items()}
            assert not c[i]['valid_single'] or scores['base']['ok']
            assert 'joint' not in codes or scores['joint']['ok']
            for n,q in enumerate(original[i]):
                key='neighbor'+str(n)
                codes[key]=training_code(q)
                scores[key]=item['original'][key]
                assert scores[key]['sha']==sha(codes[key])
            before,after,method=select(scores,item['extra'],orders[i])
            if method=='pose':
                codes[after]=datum(bridge,rotated[i][int(after[5:])],item['extra'][after])
            pin(path,dict(id=i,bind=bind,before=before,after=after,method=method,scores=scores,
                trials=trials,original=answer(codes[before],scores[before]['ok']),
                combined=answer(codes[after],method=='pose' or scores[after]['ok'])))
        rec=read(path)
        assert rec['id']==i and rec['bind']==bind
        keys=['base']+(['joint'] if b[i]['valid_single'] else [])+list(item['original'])
        ordered={k:rec['scores'][k] for k in keys}
        assert ordered['base']['sha']==bind['c'] and all(ordered[k]==v for k,v in item['original'].items())
        assert select(ordered,item['extra'],orders[i])==(rec['before'],rec['after'],rec['method'])
        for arm,key in [('original',rec['before']),('combined',rec['after'])]:
            a=rec[arm]
            assert a['sha']==sha(a['code']) and a['valid_single']==bool(a['code'])
            if key in ordered:
                assert a['valid_single']==ordered[key]['ok']
                assert not a['valid_single'] or a['sha']==ordered[key]['sha']
        return dict(id=i,sha=digest(path),method=rec['method'])

    state('joint_and_select',n=0)
    result=[]
    with ThreadPoolExecutor(max_workers=16) as pool:
        for x in pool.map(one,rows):
            result.append(x)
            if len(result)%8==0:state('joint_and_select',n=len(result))
    assert len(result)==512 and hashes==validate() and orders==geo.load()
    pin(OUT/'sealed.json',dict(protocol=policy,rows=result))
    counts={m:sum(q['method']==m for q in result) for m in ('original','pose','agreement')}
    pin(OUT/'report.json',dict(n=len(result),counts=counts,protocol=policy,seal=digest(OUT/'sealed.json'),status='completed'))


if __name__=='__main__':
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').is_file():
            try:
                state('verify')
                run()
                state('completed',n=512)
            except Exception:
                state('attention_required')
                raise

"""Supplement only missing results for ordering the training edits. No modifications to the running audit."""
import os,fcntl
from pathlib import Path
from collections import Counter
import numpy as np
from bench_manifest import digest,read
import iter88_physical as r
from iter73_physical import pin,phys,FIELDS,NORM,RAW,SCALE

PARENT=r.OUT
OUT=PARENT.parent/'order_physical'
PLAN='23eaf669317976135faa5d8d490fdaf0292170a188814623ad35ea3dc13c6948'
SLOTS=('original','cut','final')
CONTROL='51222c3f79e04e9bc694d6b7969fde0e71c96841230559679de580ab2ad0d087'


def supplement():
    assert digest(PARENT/'protocol.json')==PLAN
    assert digest(PARENT.parent/'choose_then_fit/resize_pool/report.json')==CONTROL
    p=read(PARENT/'protocol.json')
    assert p['source']==r.SOURCE and all(digest(Path(k+'.py'))==h for k,h in p['scripts'].items())
    items,tasks,groups=r.inputs()
    assert p['groups']==groups and len(tasks)==len(p['tasks'])==658
    attach=[]
    missing=[]
    for t,old in zip(tasks,p['tasks'],strict=True):
        assert dict(t,actions=list(map(list,t['actions'])))==old
        a=t['actions'][1][0]
        v=(a,t['edits'][a] is not None)
        if v in t['actions']:attach.append(SLOTS[t['actions'].index(v)])
        else:
            assert a and v[1]
            attach.append(len(missing))
            missing.append(dict(t,actions=[v]*3))
    assert len(missing)==4 and [attach.count(k) for k in SLOTS]==[230,411,13]
    pin(OUT/'protocol.json',dict(original=PLAN,diagnostic=CONTROL,script=digest(Path(__file__)),attach=attach,
        missing=missing,n=2048,scope='Training only. Compare resizing only the winner with rank-only and fitting before selection. No re-ranking or edits to prior answers.',
        gate='Extra benefit from fitting all >=.003, lower95 positive, nondecreasing single, Raw and Scale, no timeouts.'))
    if not (OUT/'sealed.json').exists():r.prepare(items,missing)
    phys.state('measure_missing')
    extra,fp=phys.assess(items,missing)
    assert all(v['original']==v['cut']==v['final'] for v in extra)
    pin(OUT/'extra.json',dict(protocol=digest(OUT/'protocol.json'),pairs=digest(OUT/'paired.json'),scoring=fp,
        seal=digest(OUT/'sealed.json'),n=4,timeouts=sum(v['final']['timeout'] for v in extra),
        status=dict(Counter(v['status'][2] for v in extra))))


def compare(groups,tasks,rows,attach,extra):
    diff=np.zeros((3,len(groups),len(FIELDS)))
    timeouts=0
    for t,v,k in zip(tasks,rows,attach,strict=True):
        mid=v[k] if isinstance(k,str) else extra[k]['final']
        scores=[v['cut'],mid,v['final']]
        timeouts+=any(a['timeout'] for a in scores)
        a,b,c=np.array([[s[f] for f in FIELDS] for s in scores],float)
        diff[:,t['index']]=[b-a,c-b,c-a]
    assert np.isfinite(diff).all() and np.allclose(diff[0]+diff[1],diff[2])
    results={}
    for name,data in zip(('resize_winner','change_order','total'),diff):
        bounds=r.bootstrap(data,groups)
        results[name]={f:dict(delta=float(d.mean()),ci95=ci.tolist(),up=int((d>1.e-6).sum()),
            down=int((d< -1.e-6).sum()),severe=int((d<-.10).sum())) for f,d,ci in zip(FIELDS,data.T,bounds)}
    m=results['change_order']
    ok=not timeouts and m[NORM]['delta']>=.003 and m[NORM]['ci95'][0]>0 and all(m[k]['delta']>=0 for k in (RAW,SCALE,'valid_single'))
    return dict(passed=bool(ok),results=results,timeouts=int(timeouts))


def finish():
    src=read(OUT/'extra.json')
    assert src['protocol']==digest(OUT/'protocol.json') and src['pairs']==digest(OUT/'paired.json') and src['seal']==digest(OUT/'sealed.json')
    options=read(OUT/'protocol.json')
    assert options['script']==digest(Path(__file__)) and options['original']==PLAN==digest(PARENT/'protocol.json')
    if not (PARENT/'report.json').is_file():
        phys.state('supplement_completed',4)
        return
    p,base=read(PARENT/'protocol.json'),read(PARENT/'report.json')
    assert base['n']==2048 and base['protocol']==PLAN and base['status']=='completed' and base['scoring']==src['scoring']
    assert base['pairs']==digest(PARENT/'paired.json') and base['seal']==digest(PARENT/'sealed.json')
    v=compare(p['groups'],p['tasks'],read(PARENT/'paired.json'),options['attach'],read(OUT/'paired.json'))
    assert all(abs(v['results']['total'][f]['delta']-base['comparisons']['rank_only'][f]['delta'])<1.e-10 for f in FIELDS)
    pin(OUT/'report.json',dict(n=2048,status='completed',source=digest(PARENT/'report.json'),supplement=digest(OUT/'extra.json'),
        protocol=src['protocol'],**v))
    phys.state('completed',2048)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(15)
    phys.OUT=r.OUT=OUT
    for folder in ('blind','scores'):(OUT/folder).mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if not (OUT/'extra.json').exists():
                phys.state('verify')
                supplement()
            finish()
        except Exception:
            phys.state('attention_required')
            raise

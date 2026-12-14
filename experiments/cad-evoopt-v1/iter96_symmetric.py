"""Compare the two sides in the same predicted representation, on frozen Dev60 programs."""
from pathlib import Path
import os,fcntl
import numpy as np
import torch
from bench_manifest import read,digest,lines,MAN
from iter33_rank import m,STORE,query,PRIOR,DEV,GEO,pin,NORM,FIELDS,RAW,SCALE,summary,family
from iter66_voted import predictors,predict

OUT=m.I/'symmetry_prediction'
SOURCE='c6bd749f3e74c29ebee1e569d49471b5f9933bd6b7beaf7669c57a99e7c7f8c3'
BASE='4bebe16ddba2affe8e99ba0fa87900b97c24d0ec91ba3eebd91940409cd5fc13'
ARMS=('predicted','permuted','silhouette')


def overlap(a,b):
    return float(np.minimum(a,b).sum()/np.maximum(a,b).sum())


def allowed(a,b,x,y):
    return family(a)!=family(b) and abs(x['geo'][0]-y['geo'][0])<.20 and y['reg']>=x['reg']-.05


def choose(delta,old,allowed_keys):
    gains={t:min(delta[t]) for t in allowed_keys if t!=old}
    best=max(gains,key=gains.get,default=old)
    return best if best!=old and gains[best]>=.020 else old


def check():
    a=dict(geo=[.2],reg=.97)
    assert allowed('joint','rotated',a,dict(geo=[.25],reg=.94))
    assert not allowed('base','joint',a,a)
    assert not allowed('joint','neighbor0',a,dict(geo=[.4],reg=.96))
    assert not allowed('base','rotated',a,dict(geo=[.21],reg=.91))
    d={'neighbor0':[.12,-.01],'neighbor1':[.02,.05]}
    assert choose(d,'base',['base','neighbor0','neighbor1'])=='neighbor1'
    assert choose(d,'base',['base','neighbor0'])=='base'
    assert choose(d,'base',['base'])=='base'
    assert overlap(np.array([1.,.5]),np.array([0.,1.]))==.25


def inputs():
    assert digest(m.OUT/'report.json')==SOURCE and digest(PRIOR/'report.json')==BASE
    r=read(m.OUT/'report.json')
    assert r['passed'] and digest(m.OUT/'sealed.json')==r['seal']
    assert read(PRIOR/'report.json')['seal']==digest(PRIOR/'sealed.json')
    assert digest(MAN/'image_dev.jsonl')==read(m.RENDER/'protocol.json')['queries']
    prev=read(PRIOR/'sealed.json')['choices']
    data=read(m.OUT/'sealed.json')
    assert data['protocol']==digest(m.OUT/'protocol.json')
    photos={r['id']:query(r)[0] for r in lines(MAN/'image_dev.jsonl')}
    groups,items=data['groups'],data['values']
    assert len(photos)==60 and groups.keys()==photos.keys()==prev.keys() and len(items)==308
    names=list(photos)
    for i,g in groups.items():
        assert g['winner']==prev[i]['combined']
        for h in sorted(set(g['keys'].values())):
            v=items[h]
            assert v['sha']==h and v['id']==i and v['ok'] and h not in photos
            f=(m.CACHE if v['generated_render'] else STORE)/(h+'.npy')
            assert digest(f)==v['file']
            photos[h]=np.load(f,allow_pickle=False)
    assert len(photos)==368
    return names,groups,items,photos


def blind():
    names,groups,items,photos=inputs()
    models=predictors()
    keys=list(photos)
    x=np.stack(list(photos.values()))
    assert x.shape==(368,3,8192) and x.dtype==np.uint8
    # Same candidate view permutation as iter32_lift. Target views stay fixed.
    shuffled=x[60:].reshape(-1,3,8,1024)[:,:,[6,2,3,7,1,4,5,0]].reshape(-1,3,8192)
    batch=np.concatenate((x,shuffled))
    v=np.concatenate([np.stack(predict(models,batch[j:j+12]),axis=1) for j in range(0,len(batch),12)])
    assert v.shape==(676,2,32,32,32) and 0<=v.min()<=v.max()<=1
    p=dict(zip(keys,v[:368],strict=True))
    q=dict(zip(keys[60:],v[368:],strict=True))
    plans={}
    for i in names:
        g=groups[i]
        old=g['winner']
        h=g['keys'][old]
        eligible=[old]
        scores={}
        for k,j in sorted(g['keys'].items()):
            if allowed(old,k,items[h],items[j]):eligible.append(k)
            a=p[i]
            scores[k]=dict(predicted=[overlap(t,u) for t,u in zip(a,p[j])],
                permuted=[overlap(t,u) for t,u in zip(a,q[j])],silhouette=[overlap(photos[i][0],photos[j][0])])
        choice={}
        for arm in ARMS:
            delta={k:(np.array(b[arm])-scores[old][arm]).tolist() for k,b in scores.items()}
            assert np.isfinite(list(delta.values())).all()
            choice[arm]=choose(delta,old,eligible)
        plans[i]=dict(before=old,eligible=eligible,scores=scores,choices=choice)
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),plans=plans))


def evaluate():
    frozen=read(OUT/'sealed.json')
    assert frozen['protocol']==digest(OUT/'protocol.json')
    prev,dev=read(PRIOR/'report.json'),read(GEO/'report.json')
    assert digest(PRIOR/'report.json')==BASE and prev['scoring']==dev['scorer'] and not prev['timeouts'] and not dev['timeouts']
    assert digest(DEV/'paired.json')==dev['pairs'] and digest(PRIOR/'paired.json')==prev['pairs']
    history=read(PRIOR/'paired.json')
    rows={r['id']:r['metrics'] for r in read(DEV/'paired.json')}
    plans=frozen['plans']
    assert len(plans)==60 and plans.keys()==rows.keys()==history.keys()
    names=sorted(plans)
    for i,t in plans.items():
        if t['before']=='rotated':rows[i]['rotated']=history[i]['combined']
        assert rows[i][t['before']]==history[i]['combined']
        assert all(rows[i][k]['valid_single'] for k in t['eligible'])
        assert set(t['choices'])==set(ARMS) and set(t['choices'].values())<=set(t['eligible'])
        # Diagnostic only, no reference pick is saved to the blind file.
        t['choices']['available']=max(t['eligible'],key=lambda k:rows[i][k][NORM])
        t['choices']['old']=t['before']
    def array(arm,k):
        return np.array([rows[i][plans[i]['choices'][arm]][k] for i in names],float)
    results={arm:{k:summary(array('old',k),array(arm,k)) for k in FIELDS} for arm in (*ARMS,'available')}
    assert abs(results['predicted'][NORM]['old']-.6955266195398547)<1.e-9
    controls={a:summary(array(a,NORM),array('predicted',NORM)) for a in ARMS[1:]}
    main=results['predicted']
    ok=main[NORM]['delta']>=.010 and main[NORM]['ci95'][0]>0 and all(main[k]['delta']>=0 for k in (RAW,SCALE,'valid_single'))
    ok=ok and all(t['delta']>0 for t in controls.values())
    pin(OUT/'report.json',dict(status='completed',n=len(names),eligible=sum(len(t['eligible'])>1 for t in plans.values()),
        results=results,controls=controls,passed=bool(ok),timeouts=0,scoring=prev['scoring'],
        protocol=frozen['protocol'],seal=digest(OUT/'sealed.json')))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    os.umask(0o077)
    os.nice(15)
    check()
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pin(OUT/'protocol.json',dict(source=SOURCE,prior=BASE,scripts={k:digest(Path(k+'.py')) for k in
            ('iter96_symmetric','iter33_rank','iter66_voted','iter32_lift','iter9_selective','iter2_index')},
            scope='Dev60, cross-family only. Matched predictions vs candidate view permutation and direct silhouette.',
            rule='Largest minimum gain at least .020, fill difference <.20, registration decrease at most .05.',
            gate='Norm gain >=.010 and lower95 positive, no Raw, Scale or valid decline, zero timeouts, beat both controls.'))
        if not (OUT/'sealed.json').exists():blind()
        if not (OUT/'report.json').exists():evaluate()

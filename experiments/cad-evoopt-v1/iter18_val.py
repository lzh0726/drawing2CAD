"""One precommitted Val60 comparison, replaying two sealed policies plus a candidate consensus."""
from pathlib import Path
import os,fcntl,time
import numpy as np
from bench_manifest import RUN,MAN,SIM,read,lines,digest,publish
from iter18_mine import OUT as MINE,summary,sha,pin,FIELDS,NORM,BASE
from iter18_dev import OUT as DEV
from iter13_val import OUT as POSE
from iter10_val import OUT as GEO,V,choose,shape,meshes,models,ix
import iter16_transfer as transfer
from iter16_transfer import k,fit

OUT=MINE.parent/'pose_agreement_val'


def state(phase):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def ready():
    for source in (MINE,DEV):
        audit=read(source/'report.json')
        assert audit['passed'] and not audit['timeouts'] and audit['seal']==digest(source/'sealed.json')
        assert audit['pairs']==digest(source/'paired.json') and audit['protocol']==digest(source/'protocol.json')
        assert all(digest(Path(name+'.py' if source==MINE else name))==v
                   for name,v in read(source/'protocol.json')['scripts'].items())
    assert digest(MINE/'protocol.json')==read(DEV/'protocol.json')['source']


def consensus(ids,images,peer,order):
    if not ids:return set()
    params,model,weights,bank=transfer.load()
    wanted={t['id']:t['key'] for i in ids for t in peer[i]}
    photos={r['id']:ix.query(r) for r in images}
    assert not set(wanted.values()).intersection(v[1] for v in photos.values())
    parents=lines(ix.PARENT)
    assert not set(photos).intersection(r['id'] for r in parents)
    take=[j for j,x in enumerate(parents) if x['id'] in wanted]
    g={parents[j]['id']:shape(blob) for j,blob in meshes(parents,take)}
    features={}
    for part in read(ix.ROOT/'index.json'):
        f=ix.path(part['shard'])
        assert digest(f)==part['sha']
        with np.load(f,allow_pickle=False) as db:
            keep=[(j,s) for j,s in enumerate(db['ids'].tolist()) if s in wanted]
            if not keep:continue
            desc,keys=db['desc'],db['keys']
            for j,s in keep:
                assert wanted[s]==keys[j]
                features[s]=desc[j].copy()
    assert features.keys()==g.keys()==wanted.keys()
    matched,median=models()
    inputs=np.stack([[photos[i][0],*[features[t['id']] for t in peer[i]]] for i in ids]).reshape(-1,3,8192)
    a=np.arange(len(inputs)).reshape(-1,4)
    vis,agree=fit.rank.extract(inputs,a)
    geo=np.array([[g[t['id']] or median for t in peer[i]] for i in ids])
    x=fit.rank.design(vis,geo,agree,'matched')
    replay=fit.rank.base.predict(x,matched['matched'])
    z=np.zeros(len(inputs))
    z[a[:,0]]=k.forecast(k.design(inputs[a[:,0]],params),bank,weights)
    cues=fit.extra_features(inputs,a,geo,z)
    scores=fit.rank.base.predict(fit.augment(x,cues,'both'),model)
    assert np.isfinite(scores).all()
    agreed=set()
    for j,i in enumerate(ids):
        o=order[i]
        assert choose(o['before'],o['valid'],replay[j])==o['after']
        if choose(o['before'],o['valid'],scores[j])==o['after']:agreed.add(i)
    return agreed


def select():
    for path in [POSE,GEO,V]:
        r=read(path/'report.json')
        assert r['seal']==digest(path/'sealed.json')
    assert digest(V/'admitted.json')==read(GEO/'protocol.json')['candidates']
    assert digest(V/'sealed.json')==read(GEO/'protocol.json')['previous']==read(POSE/'protocol.json')['val']
    assert digest(MAN/'image_val.jsonl')==read(GEO/'protocol.json')['population']==read(POSE/'protocol.json')['images']
    proto=read(POSE/'protocol.json')
    assert digest(ix.ROOT/'index.json')==proto['gallery']
    audit=read(SIM/'split_audit.json')
    assert proto['source']==digest(ix.PARENT)==audit['pool_candidates_sha256']
    assert audit['status']=='passed' and not any(audit['intersections'].values())
    files=['iter18_val','iter16_transfer','iter16_kernel','iter13_val','iter10_val','iter8_material','iter9_neighbors']
    pin(OUT/'protocol.json',dict(development=[digest(s/'report.json') for s in (MINE,DEV)],
        scripts={s:digest(Path(s+'.py')) for s in files},scope='same 60 as prior confirmations, no search',
        sources=[digest(s/'sealed.json') for s in (POSE,GEO,V)],rule=read(MINE/'protocol.json')['rule'],
        gate='paired Norm >= +.010 and lower95 positive vs original bank80, no loss in valid_single, raw or scale, no timeout',
        seed=42,resamples=10000))
    images=lines(MAN/'image_val.jsonl')
    order=read(GEO/'sealed.json')['orders']
    peer=read(V/'admitted.json')['neighbors']
    assert len(order)==len(images)==60 and order.keys()==peer.keys()=={r['id'] for r in images}
    moved=set()
    for t in read(POSE/'sealed.json')['rows']:
        i=t['id']
        f=POSE/'blind'/(i+'.json')
        assert digest(f)==t['sha']
        rec=read(f)
        assert rec['before']==order[i]['before']
        if rec['choice']!='prior':
            assert sha(rec['code'])==rec['sha']
            moved.add(i)
    changes=sorted(i for i,r in order.items() if r['before']!=r['after'])
    assert all(order[i]['high'] and order[i]['before'].startswith('neighbor') for i in changes)
    agreed=consensus(changes,images,peer,order)
    picks={i:'pose' if i in moved else 'agreement' if i in agreed else 'original' for i in order}
    pin(OUT/'sealed.json',dict(choices=picks,agreement=sorted(agreed),protocol=digest(OUT/'protocol.json')))

def assess():
    lock=read(OUT/'sealed.json')
    assert lock['protocol']==digest(OUT/'protocol.json')
    cfg=read(OUT/'protocol.json')
    assert all(digest(Path(s+'.py'))==h for s,h in cfg['scripts'].items())
    assert cfg['sources']==[digest(s/'sealed.json') for s in (POSE,GEO,V)]
    p,g=[read(s/'report.json') for s in (POSE,GEO)]
    assert p['pairs']==digest(POSE/'paired.json') and g['paired']==digest(GEO/'paired.json')
    fp=read(BASE/'metrics/C.json')['scoring_implementation']
    assert fp==p['scoring']==g['scoring'] and p['timeouts']==g['timeouts']==0
    pose,geo=[read(s/'paired.json') for s in (POSE,GEO)]
    choices=lock['choices']
    assert len(choices)==60 and pose.keys()==geo.keys()==choices.keys()
    assert set(lock['agreement'])<=choices.keys()
    rows={}
    for i,c in choices.items():
        a,b=geo[i]
        assert all(a[f]==pose[i]['old'][f] for f in FIELDS)
        assert pose[i]['switch']==(c=='pose')
        options=dict(original=a,pose=pose[i]['new'],agreement=b if i in lock['agreement'] else a)
        rows[i]=dict(options,combined=options[c])
    pin(OUT/'paired.json',rows)
    def value(name,f=NORM):return np.array([rows[i][name][f] for i in sorted(rows)],float)
    metrics={f:summary(value('original',f),value('combined',f)) for f in FIELDS}
    prior=read(V/'report.json')['methods']['three']
    assert not prior['timeouts'] and all(abs(metrics[f]['old']-prior['mean'][f])<1.e-9 for f in FIELDS)
    passed=metrics[NORM]['delta']>=.010 and metrics[NORM]['ci95'][0]>0
    passed=passed and all(metrics[f]['delta']>=0 for f in ('iou_raw','iou_scale_aligned','valid_single'))
    versus={k:summary(value(k),value('combined')) for k in ('pose','agreement')}
    counts={k:list(choices.values()).count(k) for k in ('original','pose','agreement')}
    pin(OUT/'report.json',dict(n=60,passed=bool(passed),metrics=metrics,versus=versus,counts=counts,
        timeouts=0,scoring=fp,protocol=lock['protocol'],seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json')))


if __name__=='__main__':
    os.umask(0o077)
    os.nice(12)
    ready()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('select')
                if not (OUT/'sealed.json').exists():select()
                state('score')
                assess()
                state('completed')
            except Exception:
                state('attention_required')
                raise

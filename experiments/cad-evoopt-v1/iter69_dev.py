"""Dev60 only. Repeat the two-ranker decision and three-vote cut on bank winners."""
import base64,os,fcntl
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import torch
import iter18_dev as dev
import iter66_mine as m
from iter52_pool import ix,LIB,meshes,shape,models,projections,inverse_view,scores
from iter11_datum import frame,offset
from iter2_library import training_code
from iter11_pose import transform
from bench_manifest import read,lines,digest,MAN,SIM,RUN
from iter2_joint import pin,sha,NORM,SCALE,RAW,FIELDS
from iter9_selective import summary

OUT=m.D/'consensus_dev'
PRIOR='4bebe16ddba2affe8e99ba0fa87900b97c24d0ec91ba3eebd91940409cd5fc13'


def inputs():
    assert digest(dev.OUT/'report.json')==PRIOR
    old=read(dev.OUT/'report.json')
    assert old['seal']==digest(dev.OUT/'sealed.json') and old['protocol']==digest(dev.OUT/'protocol.json')
    assert read(dev.OUT/'protocol.json')['blind']==[digest(f/'sealed.json') for f in (dev.GEO,dev.DEV,dev.POSE,dev.DATUM)]
    photo=MAN/'image_dev.jsonl'
    assert digest(photo)==read(dev.GEO/'protocol.json')['photos']
    a=read(SIM/'split_audit.json')
    assert a['status']=='passed' and not any(a['intersections'].values()) and digest(ix.PARENT)==a['pool_candidates_sha256']
    views={v['id']:v for v in lines(photo)}
    assert all(Path(t).resolve().is_relative_to(Path('/data/lzh')) and 'holdout' not in Path(t).resolve().parts
               for row in views.values() for t in row['images'])
    assert len(views)==60 and set(views).isdisjoint(v['id'] for v in lines(ix.PARENT))
    assert digest(dev.POSE/'admitted.json')==read(dev.POSE/'sealed.json')['admission']
    assert digest(dev.DEV/'admitted.json')==read(dev.GEO/'protocol.json')['neighbors']
    fixed=read(dev.DEV/'admitted.json')['neighbors']
    extra=read(dev.POSE/'admitted.json')['neighbors']
    earlier=read(dev.OUT/'sealed.json')['choices']
    sealed={v['id']:v['sha'] for v in read(dev.DEV/'sealed.json')}
    poses={v['id']:v['hash'] for v in read(dev.POSE/'sealed.json')['rows']}
    shifted={v['id']:v for v in read(dev.DATUM/'sealed.json')['rows']}
    assert views.keys()==fixed.keys()==extra.keys()==earlier.keys()==sealed.keys()==poses.keys()==shifted.keys()
    data={}
    for i in sorted(views):
        prior=earlier[i]['combined']
        if prior in ('joint','base'):continue
        f=dev.DEV/'blind'/(i+'.json')
        h=dev.POSE/'blind'/(i+'.json')
        assert digest(f)==sealed[i] and digest(h)==poses[i]
        old=read(f)['visual']
        pose=read(h)
        current=pose['selected'] if prior=='rotated' else prior
        c={}
        for j,v in enumerate(fixed[i]):
            k='neighbor'+str(j)
            if not old[k]['ok']:continue
            code=training_code(v)
            assert old[k]['sha']==sha(code)
            c[k]=dict(source=v['id'],key=v['key'],turn=0,code=code,sha=sha(code))
        for k,z in sorted(pose['candidates'].items()):
            if not z['ok']:continue
            v=extra[i][int(k[5:])]
            src=training_code(v)
            assert z['source_sha']==sha(src) and v['turn']==z['turn']
            code=transform(src,v['turn']) if v['turn'] else src
            assert code==z['program']
            if current==k and shifted[i]['changed']:
                code=shifted[i]['code']
                assert sha(code)==shifted[i]['sha']
            c[k]=dict(source=v['id'],key=v['key'],turn=v['turn'],code=code,sha=sha(code))
        assert current in c
        data[i]=dict(current=current,candidates=c)
    assert len(data)==44
    return views,data


# Same descriptor, geometry and per-turn image inputs as the frozen round 52 scorer.
def rank(views,data):
    needed={v['source']:v['key'] for row in data.values() for v in row['candidates'].values()}
    assert set(needed).isdisjoint(views)
    desc={}
    for part in read(ix.ROOT/'index.json'):
        p=ix.path(part['shard'])
        assert digest(p)==part['sha']
        with np.load(p,allow_pickle=False) as z:
            ids=z['ids'].tolist()
            wanted=[j for j,k in enumerate(ids) if k in needed]
            if not wanted:continue
            db,keys=z['desc'],z['keys']
            for j in wanted:
                assert needed[ids[j]]==keys[j]
                desc[ids[j]]=db[j].copy()
    assert desc.keys()==needed.keys()
    assert digest(LIB/'retrieved.json')==read(LIB/'report.json')['retrieved']
    geo=read(LIB/'retrieved.json')
    missing=sorted(needed.keys()-geo.keys())
    if missing:
        slots=[dict(id=i) for i in missing]
        for j,blob in meshes(slots,range(len(slots))):geo[missing[j]]=shape(blob)
    assert needed.keys()<=geo.keys()
    _,median=models()
    images,by_turn,programs,dims={},{},{},{}
    for i,row in data.items():
        pics=[cv2.imread(f,cv2.IMREAD_COLOR) for f in views[i]['images']]
        for name,v in row['candidates'].items():
            k=v['turn']
            key=(i,k)
            if key not in images:
                images[key]=ix.describe(inverse_view(pics,projections(k),k))[0]
                by_turn[key]=[]
            h=(i,name)
            by_turn[key].append(h)
            programs[h]=desc[v['source']]
            dims[h]=geo[v['source']] or median
    return scores(images,by_turn,programs,dims)


def choose(views,data):
    scores=rank(views,data)
    matched=read(dev.GEO/'sealed.json')
    estimated=read(dev.OUT/'kernel/sealed.json')
    picked={}
    for i,r in data.items():
        c=r['candidates']
        def top(method,keys):return max(keys,key=lambda k:scores[i,k][method])
        if matched[i]['original'].startswith('neighbor'):
            for method,expected in [('geometry',matched[i]['matched']),('kernel',estimated[i]['after'])]:
                assert top(method,[k for k in c if k.startswith('neighbor')])==expected
        u,v=[top(method,c) for method in ('geometry','kernel')]
        k=u if u==v else r['current']
        picked[i]=dict(current=r['current'],geometry=u,kernel=v,winner=k)
    return picked


def build(views,data):
    m.state('rank')
    picks=choose(views,data)
    pin(OUT/'choices.json',picks)
    m.cp.OUT=OUT
    bridge=m.cp.sandbox()
    def candidate(i):
        k=picks[i]['winner']
        v=data[i]['candidates'][k].copy()
        if k!=picks[i]['current'] and v['turn']:
            dims,center,_=frame(bridge,training_code(dict(id=v['source'])))
            delta,_=offset(v['turn'],dims,center)
            if np.linalg.norm(delta)>=1.e-6*dims.max():
                v['code']+='\nresult = result.translate('+repr(tuple(delta.tolist()))+')'
                v['sha']=sha(v['code'])
        return i,({'winner':k},{k:v})
    with ThreadPoolExecutor(4) as pool:rows=dict(pool.map(candidate,sorted(data)))
    pin(OUT/'picked.json',rows)
    models=m.vote.predictors()
    m.vote.check(models)
    m.prepare(views,rows,models)
    pin(OUT/'joined.json',dict(protocol=digest(OUT/'protocol.json'),choices=digest(OUT/'choices.json'),
        picked=digest(OUT/'picked.json'),cut=digest(OUT/'sealed.json')))


def assess():
    from score_stage import p1
    join=read(OUT/'joined.json')
    assert join==dict(protocol=digest(OUT/'protocol.json'),choices=digest(OUT/'choices.json'),
        picked=digest(OUT/'picked.json'),cut=digest(OUT/'sealed.json'))
    prior=read(dev.OUT/'report.json')
    fp=''.join(digest(p1.LEGACY/name) for name in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert prior['pairs']==digest(dev.OUT/'paired.json') and fp==prior['scoring'] and prior['timeouts']==0
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    old=read(dev.OUT/'paired.json')
    picks=read(OUT/'choices.json')
    rows=read(OUT/'picked.json')
    files=read(OUT/'sealed.json')
    assert len(refs)==60 and refs.keys()==old.keys() and len(picks)==44
    assert files['protocol']==join['protocol'] and files['files'].keys()==picks.keys()==rows.keys()
    def one(i):
        ref=refs[i]
        def score(text):
            dst=OUT/'scores'/(sha(ref['step_sha256']+fp+text)+'.json')
            if not dst.exists():
                path=Path(ref['step_path']).resolve()
                assert path.is_relative_to(Path('/data/lzh')) and 'holdout' not in path.parts and digest(path)==ref['step_sha256']
                enc=base64.b64encode(path.read_bytes()).decode()
                mtr=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+text+'\n```',enc)
                timeout=mtr.get('status')=='scoring_timeout'
                pin(dst,dict(**{f:0 if timeout else mtr[f] for f in FIELDS},timeout=timeout))
            return read(dst)
        b=old[i]['combined']
        first=after=guard=b
        if i in picks:
            path=OUT/'blind'/(i+'.json')
            assert digest(path)==files['files'][i]
            r=read(path)
            k=picks[i]['winner']
            assert r['id']==i and r['protocol']==join['protocol'] and r['keys']['winner']==k
            v=rows[i][1][k]
            assert sha(v['code'])==v['sha']
            if k!=picks[i]['current']:first=score(v['code'])
            z=r['answers'][k]
            after=score(z['code']) if z['applied'] else first
            guard=after if z['visual_ok'] else first
        return i,dict(original=b,consensus=first,both=after,guarded=guard)
    m.state('occt')
    results={}
    with ThreadPoolExecutor(4) as pool:
        for i,x in pool.map(one,sorted(refs)):
            results[i]=x
            m.state('occt',len(results))
    pin(OUT/'paired.json',results)
    value=lambda k,f:np.array([x[k][f] for x in results.values()],float)
    stats={k:{f:summary(value('original',f),value(k,f)) for f in FIELDS} for k in ('consensus','both','guarded')}
    t=stats['guarded']
    assert all(abs(t[f]['old']-prior['methods']['combined'][f]['new'])<1.e-10 for f in FIELDS)
    timeouts=sum(any(x.get('timeout') for x in v.values()) for v in results.values())
    ok=t[NORM]['delta']>=.010 and t[NORM]['ci95'][0]>0 and not timeouts and all(t[f]['delta']>=0 for f in (RAW,SCALE,'valid_single'))
    pin(OUT/'report.json',dict(status='completed',passed=bool(ok),n=60,protocol=join['protocol'],
        seal=digest(OUT/'joined.json'),pairs=digest(OUT/'paired.json'),scoring=fp,metrics=stats,timeouts=timeouts,
        bank=len(picks),overrides=sum(k['winner']!=k['current'] for k in picks.values()),
        extra_occt=len(list((OUT/'scores').glob('*.json')))))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    os.umask(0o077)
    os.nice(12)
    m.OUT=OUT
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for name in ('blind','scores'):(OUT/name).mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                m.state('verify')
                views,data=inputs()
                pin(OUT/'protocol.json',dict(n=60,original=PRIOR,source=digest(m.D/'consensus_cut/report.json'),
                    scripts={k:digest(Path(k+'.py')) for k in ['iter69_dev','iter52_pool','iter66_mine','iter66_voted','iter33_rank']},
                    scope='Dev60 only. Keep all 16 model winners. Use both first-place votes to override bank winners.',
                    main='Apply identical material cuts when wire/registered score gain >.003 and reg loss <=.015.',
                    gate='vs frozen round18: Norm gain >=.010 and lower95 positive, nondeclining Raw Scale single and no timeouts.'))
                if not (OUT/'joined.json').exists():build(views,data)
                assess()
                m.state('completed',60)
            except Exception:
                m.state('attention_required')
                raise

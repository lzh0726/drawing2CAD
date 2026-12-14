"""Score generated and retrieved programs on the same rendered and geometric inputs."""
from pathlib import Path
from collections import Counter
import os,fcntl,numpy as np
import iter33_measure as m
import iter16_transfer as frozen
from iter2_joint import FIELDS,NORM,SCALE,RAW,pin
from bench_manifest import read,digest,lines,MAN
from iter2_index import query
from iter9_neighbors import models,rank
from iter9_selective import summary
from iter18_dev import OUT as PRIOR,GEO
from iter6_render_dev import DEV,STORE

OUT=m.I/'common_rank'
ARMS=('visual','geometry','kernel','within','cross','joint')
MARGIN=.020
SIL_DROP=.015


def family(name):
    return 'model' if name in ('base','joint') else 'retrieval'


def decisions(old,features):
    """Require two scores to agree on a replacement over the original answer."""
    original=features[old]
    eligible=[key for key in sorted(features) if features[key]['reg']>=original['reg']-SIL_DROP]
    def best(metric,keys):
        key=max(keys,key=lambda k:features[k][metric])
        return key if features[key][metric]-original[metric]>=MARGIN else old
    def consensus(keys):
        a=best('geometry',keys)
        return a if a==best('kernel',keys) else old
    chosen={k:best(k,eligible) for k in ARMS[:3]}
    chosen['within']=consensus([t for t in eligible if family(t)==family(old)])
    chosen['cross']=consensus([old]+[t for t in eligible if family(t)!=family(old)])
    chosen['joint']=consensus(eligible)
    return chosen,eligible


def check():
    def score(m,k,r):return dict(visual=m,geometry=m,kernel=k,reg=r)
    a=score(.4,.4,.91)
    b=score(.5,.43,.90)
    c=score(.52,.41,.92)
    d=score(.9,.9,.89)
    picked,ok=decisions('joint',dict(joint=a,neighbor0=b,base=c,rotated=d))
    assert set(ok)=={'joint','neighbor0','base'} and picked['joint']=='joint'
    assert picked['cross']=='neighbor0' and picked['within']=='joint'
    assert decisions('rotated',dict(rotated=a,base=b))[0]['joint']=='base'
    assert decisions('base',dict(base=a,joint=b))[0]['joint']=='joint'
    assert decisions('neighbor1',dict(neighbor1=a,neighbor2=c))[0]['joint']=='neighbor1'


def protocol():
    assert digest(PRIOR/'report.json')=='4bebe16ddba2affe8e99ba0fa87900b97c24d0ec91ba3eebd91940409cd5fc13'
    fit=m.I/'interval_ranking'
    assert read(fit/'report.json')['weights']==digest(fit/'weights.npz')
    return dict(source=digest(m.OUT/'protocol.json'),prior=digest(PRIOR/'report.json'),
        model=[digest(d/'report.json') for d in (fit,rank.OUT,frozen.k.OUT)],
        implementation={x:digest(Path(x)) for x in ['iter33_rank.py','iter33_measure.py','iter5_rank.py',
            'iter8_rank.py','iter9_neighbors.py','iter16_transfer.py','iter16_kernel.py','iter14_rank.py']},
        population='Dev60. Only previously verified executable predictions. No reference at selection.',
        margin=MARGIN,reg_loss=SIL_DROP,primary='joint',
        rule='Both geometry scorers must agree on the same winner and both margins. Missing replay keeps original.',
        gate='Joint gain >=.010, paired lower95>0, no decline Raw, Scale or single. Zero timeouts.')


def scores(targets,keys,candidates,geom):
    # Scores are per-pair. Pack groups of three, repeating the last pair only for padding.
    idx=[]
    codes=[]
    images=list(targets.values())
    for j,(i,names) in enumerate(keys.items()):
        for h in names:
            codes.append(h)
            images.append(candidates[h])
        padded=list(range(len(images)-len(names),len(images)))
        padded.extend([padded[-1]]*((-len(names))%3))
        idx.extend([[j]+padded[t:t+3] for t in range(0,len(padded),3)])
    assert list(targets)==list(keys) and len(set(codes))==len(codes)
    images=np.stack(images)
    group=np.asarray(idx)
    order=group[:,1:]-len(keys)
    vis,a=rank.extract(images,group)
    geo=np.stack([geom[h] for h in codes])[order]
    f=rank.design(vis,geo,a,'matched')
    with np.load(m.I/'interval_ranking/weights.npz',allow_pickle=False) as w:visual=rank.base.predict(vis,dict(w))
    matched,_=models()
    geometry=rank.base.predict(f,matched['matched'])
    params,model,weights,bank=frozen.load()
    z=np.zeros(len(images))
    z[:len(keys)]=frozen.k.forecast(frozen.k.design(images[:len(keys)],params),bank,weights)
    extra=frozen.fit.extra_features(images,group,geo,z)
    kernel=rank.base.predict(frozen.fit.augment(f,extra,'both'),model)
    out={}
    values=np.stack((visual,geometry,kernel),axis=-1)
    assert values.shape==(*order.shape,3) and np.isfinite(values).all()
    for h,v in zip(order.ravel(),values.reshape(-1,3)):
        key=codes[h]
        if key in out:assert np.allclose(list(out[key].values()),v,atol=1.e-6)
        out[key]=dict(zip(ARMS[:3],v.tolist()))
    return out


def select():
    cfg=protocol()
    pin(OUT/'protocol.json',cfg)
    with (m.OUT/'lock').open('r') as f:fcntl.flock(f,fcntl.LOCK_SH)
    r=read(m.OUT/'report.json')
    assert r['status']=='completed' and r['protocol']==cfg['source'] and r['seal']==digest(m.OUT/'sealed.json')
    if not r['passed']:
        pin(OUT/'report.json',dict(status='screen_failed',source=digest(m.OUT/'report.json'),passed=False))
        return False
    prior=read(PRIOR/'report.json')
    assert digest(PRIOR/'sealed.json')==prior['seal']
    previous=read(PRIOR/'sealed.json')['choices']
    data=read(m.OUT/'sealed.json')
    assert data['protocol']==cfg['source'] and previous.keys()==data['groups'].keys()
    assert digest(MAN/'image_dev.jsonl')==read(m.RENDER/'protocol.json')['queries']
    targets={r['id']:query(r)[0] for r in lines(MAN/'image_dev.jsonl')}
    assert len(targets)==60 and targets.keys()==previous.keys()
    inputs,keys,candidates,geom={},{},{},{}
    for i,group in data['groups'].items():
        assert previous[i]['combined']==group['winner']
        names=sorted(set(group['keys'].values()))
        if not all(data['values'][h]['ok'] for h in names):continue
        inputs[i]=targets[i]
        keys[i]=names
        for h in names:
            rec=data['values'][h]
            assert rec['id']==i and rec['sha']==h
            file=(m.CACHE if rec['generated_render'] else STORE)/(h+'.npy')
            assert digest(file)==rec['file']
            candidates[h]=np.load(file,allow_pickle=False)
            geom[h]=rec['geo']
    estimated=scores(inputs,keys,candidates,geom)
    choices={}
    for i,group in data['groups'].items():
        old=group['winner']
        row=dict(before=old,picks=dict.fromkeys(ARMS,old),eligible=[old])
        if i in inputs:
            node={k:dict(**estimated[h],reg=data['values'][h]['reg']) for k,h in group['keys'].items()}
            row['picks'],row['eligible']=decisions(old,node)
            row['estimated']=node
        choices[i]=row
    pin(OUT/'sealed.json',dict(choices=choices,source=digest(m.OUT/'report.json'),protocol=digest(OUT/'protocol.json')))
    return True


def assess():
    cfg=protocol()
    sealed=read(OUT/'sealed.json')
    assert cfg==read(OUT/'protocol.json') and sealed['protocol']==digest(OUT/'protocol.json')
    assert sealed['source']==digest(m.OUT/'report.json')
    r=read(PRIOR/'report.json')
    old=read(GEO/'report.json')
    assert old['scorer']==r['scoring'] and not r['timeouts'] and not old['timeouts']
    assert digest(PRIOR/'paired.json')==r['pairs'] and digest(DEV/'paired.json')==old['pairs']
    history=read(PRIOR/'paired.json')
    rows={q['id']:q['metrics'] for q in read(DEV/'paired.json')}
    assert len(rows)==60 and rows.keys()==history.keys()==sealed['choices'].keys()
    plans=sealed['choices']
    for i,s in plans.items():
        if s['before']=='rotated':rows[i]['rotated']=history[i]['combined']
        assert rows[i][s['before']]==history[i]['combined']
        assert all(rows[i][c]['valid_single'] for c in s['eligible'])
        if 'estimated' in s:
            decisions0,elig=decisions(s['before'],s['estimated'])
            assert decisions0==s['picks'] and elig==s['eligible']
    def metrics(name):
        counts=Counter()
        pairs=[]
        for i,s in plans.items():
            a=s['before']
            b=s['picks'][name] if name!='upper' else max(s['eligible'],key=lambda t:rows[i][t][NORM])
            pairs.append((rows[i][a],rows[i][b]))
            if a!=b:counts[family(a)+'_to_'+family(b)]+=1
        results={}
        for f in FIELDS:
            x,y=np.array([[a[f],b[f]] for a,b in pairs],float).T
            results[f]=summary(x,y)
        assert abs(results[NORM]['old']-.6955266195398547)<1.e-9
        return dict(changes=dict(counts),metrics=results)
    groups={k:metrics(k) for k in (*ARMS,'upper')}
    t=groups['joint']['metrics']
    ok=t[NORM]['delta']>=.010 and t[NORM]['ci95'][0]>0 and all(t[f]['delta']>=0 for f in [RAW,SCALE,'valid_single'])
    pin(OUT/'report.json',dict(status='completed',n=len(rows),groups=groups,passed=bool(ok),timeouts=0,
        scoring=r['scoring'],protocol=digest(OUT/'protocol.json'),seal=digest(OUT/'sealed.json')))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check()
        if not (OUT/'report.json').exists() and select():assess()

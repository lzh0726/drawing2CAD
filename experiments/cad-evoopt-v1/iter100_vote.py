"""Dev60: choose among frozen candidates using disjoint Stage A shape witnesses."""
from pathlib import Path
import os,fcntl
import numpy as np
import iter99_witness as t
from iter33_rank import read,digest,PRIOR,GEO,DEV,pin,summary,NORM,RAW,SCALE,FIELDS,family

LOCK='9676f2959266156c5a7851be9bcdb7128910fa25bd10ca4ac1c4e6016d08264a'
OUT=t.OUT.parent/'witness_vote'
ARMS=('volume','silhouette','wrong_question')


def diagonal(a):
    """Orthographic silhouettes along the four body diagonals. Opposite rays coincide."""
    z,y,x=np.nonzero(a)
    n=len(a)
    masks=np.zeros((4,2*n-1,2*n-1),bool)
    for k,(i,j) in enumerate(((1,1),(-1,1),(1,-1),(-1,-1))):
        masks[k,x+i*z+(n-1 if i<0 else 0),y+j*z+(n-1 if j<0 else 0)]=True
    return np.packbits(masks.reshape(4,-1),axis=1)


def iou(a,b):
    inter=np.bitwise_count(a&b).sum(axis=-1)
    union=np.bitwise_count(a|b).sum(axis=-1)
    assert np.all(union>0)
    return float(np.mean(inter/union))


def pick(old,scores):
    best=old
    best_gain=-1.
    for k in sorted(scores):
        delta=np.asarray(scores[k])-scores[old]
        assert delta.shape[0]==2 and delta.shape[1]>=2 and np.isfinite(delta).all()
        gain=delta.mean(axis=1).min()
        if gain>=.04 and gain>best_gain and np.all(3*(delta>0).sum(axis=1)>=2*delta.shape[1]):
            best,best_gain=k,gain
    return best


def tests():
    a=np.zeros((8,8,8),np.uint8)
    a[1,2,3]=a[3,4,5]=1
    b=a.copy()
    b[1,2,3]=0
    sil=diagonal(a)
    assert sorted(np.bitwise_count(sil).sum(-1).tolist())==[1,2,2,2]
    assert iou(sil,sil)==1. and iou(sil,diagonal(b))==.625
    assert iou(np.packbits(a),np.packbits(b))==.5
    s={'old':[[.6,.6,.6]]*2,'new':[[.7,.7,.58]]*2}
    assert pick('old',s)=='new'
    s['new']=[[.99,.5,.5]]*2
    assert pick('old',s)=='old'
    s['new']=[[.7]*3,[.63]*3]
    assert pick('old',s)=='old'


def load_shapes(p,files):
    shape={}
    flags={}
    for h in p['hashes']:
        if not files[h]:
            flags[h]='missing'
            continue
        f=t.CACHE/(h+'.json')
        assert digest(f)==files[h]
        obj=read(f)
        assert obj['protocol']==LOCK and obj['code']==h
        c=obj['observed']
        if any(abs(c['grids'][str(n)]['volume_ratio']-1)>.10 for n in t.N):
            flags[h]='volume_error'
            continue
        shape[h]={}
        for n in t.N:
            a=t.decode(c,n)
            shape[h][n]=(a,diagonal(np.unpackbits(a).reshape(n,n,n)))
    return shape,flags


def seal(p):
    data=read(t.OUT/'sealed.json')
    assert data['protocol']==LOCK and sorted(data['files'])==p['hashes']
    shape,flags=load_shapes(p,data['files'])
    decisions={}
    pools={}
    for i,row in sorted(p['plans'].items()):
        old=row['old']
        names=row['eligible']
        decisions[i]=dict(old=old,choices=dict.fromkeys(ARMS,old),available=[old])
        if len(set(names.values()))<2 or names[old] not in shape:continue
        kept=[]
        for h in row['witnesses']:
            assert h not in names.values()
            if h not in shape:continue
            if any(all(iou(shape[h][n][0],shape[j][n][0])>.98 for n in t.N) for j in kept):continue
            kept.append(h)
        if len(kept)<2:continue
        available=[k for k in names if names[k] in shape]
        if len(set(names[k] for k in available))<2:continue
        decisions[i].update(available=available,witnesses=kept)
        pools[i]=kept
    ids=sorted(pools)
    assert len(ids)>1
    for i,wrong in zip(ids,ids[1:]+ids[:1]):
        row=decisions[i]
        assert i!=wrong
        row.update(wrong=wrong,scores={})
        for arm in ARMS:
            peers=pools[wrong if arm=='wrong_question' else i]
            slot=int(arm=='silhouette')
            scores={}
            for k in row['available']:
                h=p['plans'][i]['eligible'][k]
                scores[k]=[[iou(shape[h][n][slot],shape[g][n][slot]) for g in peers] for n in t.N]
            row['scores'][arm]=scores
            row['choices'][arm]=pick(row['old'],scores)
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),decisions=decisions,flags=flags))


def assess():
    f=read(OUT/'sealed.json')
    assert f['protocol']==digest(OUT/'protocol.json')
    assert digest(PRIOR/'report.json')=='4bebe16ddba2affe8e99ba0fa87900b97c24d0ec91ba3eebd91940409cd5fc13'
    a,b=read(PRIOR/'report.json'),read(GEO/'report.json')
    assert a['scoring']==b['scorer'] and not a['timeouts'] and not b['timeouts']
    assert digest(PRIOR/'paired.json')==a['pairs'] and digest(DEV/'paired.json')==b['pairs']
    prev=read(PRIOR/'paired.json')
    actual={q['id']:q['metrics'] for q in read(DEV/'paired.json')}
    plans=f['decisions']
    assert len(plans)==60 and plans.keys()==prev.keys()==actual.keys()
    used=0
    for i,q in plans.items():
        old=q['old']
        if old=='rotated':actual[i][old]=prev[i]['combined']
        assert actual[i][old]==prev[i]['combined']
        assert all(actual[i][k]['valid_single'] for k in q['available'])
        for arm in ARMS:
            assert q['choices'][arm]==(pick(old,q['scores'][arm]) if 'scores' in q else old)
        if 'scores' in q:used+=1
        q['choices']['original']=old
        q['choices']['upper']=max(q['available'],key=lambda k:actual[i][k][NORM])
    def arr(arm,k):
        return np.array([actual[i][q['choices'][arm]][k] for i,q in sorted(plans.items())],float)
    metrics={arm:{k:summary(arr('original',k),arr(arm,k)) for k in FIELDS} for arm in (*ARMS,'upper')}
    main=metrics['volume']
    assert abs(main[NORM]['old']-.6955266195398547)<1.e-9
    ctrl={k:summary(arr(k,NORM),arr('volume',NORM)) for k in ARMS[1:]}
    ok=(main[NORM]['delta']>=.010 and main[NORM]['ci95'][0]>0 and all(main[k]['delta']>=0 for k in (RAW,SCALE,'valid_single'))
        and all(v['delta']>0 for v in ctrl.values()))
    changes=[]
    for i,q in plans.items():
        old,new=q['old'],q['choices']['volume']
        if old==new:continue
        changes.append(dict(case=i[:8],old=old,new=new,cross=family(old)!=family(new),voters=len(q['witnesses']),
            norm=[actual[i][k][NORM] for k in [old,new]],raw=[actual[i][k][RAW] for k in [old,new]]))
    pin(OUT/'report.json',dict(status='completed',n=60,eligible=used,omitted=len(f['flags']),passed=bool(ok),
        seal=digest(OUT/'sealed.json'),protocol=f['protocol'],metrics=metrics,controls=ctrl,changes=changes,timeouts=0,scoring=a['scoring']))


def main():
    tests()
    assert digest(t.OUT/'protocol.json')==LOCK
    p=read(t.OUT/'protocol.json')
    assert p['source']==t.SOURCE and p['script']==digest(Path('iter99_witness.py'))
    r=read(t.OUT/'report.json')
    assert r['status']=='completed' and r['protocol']==LOCK and r['seal']==digest(t.OUT/'sealed.json')
    pin(OUT/'protocol.json',dict(source=LOCK,grid_seal=r['seal'],script=digest(Path(__file__)),
      screen='At most 10 percent absolute volume discrepancy in each grid. Both 64 and 96 must gain >=.04 with 2/3 wins. Maximize minimum gain.',
      gate=p['gate'],controls=p['controls']))
    if not (OUT/'sealed.json').exists():seal(p)
    if not (OUT/'report.json').exists():assess()


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()

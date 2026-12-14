"""Dev only. Rerank immutable same-object programs by predicted occupancy moments."""
import os,sys,fcntl,base64,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from bench_manifest import MAN,read,lines,publish,digest
from iter2_joint import pin,sha,FIELDS,NORM,SCALE,RAW
from no_retrieval_data64 import STEP,occupancy
from no_retrieval_response import ROOT,CACHE,OUT as SRC
import no_retrieval_mass as mass

OUT=ROOT/'dev_moments_v1'
PARENTS=[ROOT/k for k in ['dev_common64_v1','dev_sections_v1']]
HINT=CACHE/'fields/original.npy'
AXIS=(np.arange(64)-31.5)*STEP


def moments(a):
    assert a.shape==(64,64,64) and a.min()>=0 and a.max()<=1 and a.sum()>0
    marg=np.stack([a.sum(axis=k,dtype=np.float64) for k in [(1,2),(0,2),(0,1)]])
    marg/=marg.sum(axis=1,keepdims=True)
    c=marg@AXIS
    r=np.sqrt((marg*(AXIS-c[:,None])**2).sum())
    return c,r


def raster(v,vol):
    if np.abs(v).max()>32*STEP or vol<=0:return
    for sub in (2,4):
        f,o=occupancy(v,sub)
        if o<=(80 if sub==2 else 240) and abs(f.sum()*STEP**3/vol-1)<=.12:
            return np.clip(f,0.,1.)


def measure(bridge,m,span,target,tc,tr):
    try:
        data=bridge.sandbox_run(dict(exec_render=True,render_views=False,lattice=True,code=m['code'],cand_timeout=90),timeout=145)
    except bridge.OCCTCandidateError:return {}
    a=data.get('report',{})
    if not data.get('ok') or not a.get('valid_single') or not a.get('tri'):return {}
    p=span/m['span']
    v=np.frombuffer(base64.b64decode(a['tri']),'<f4').reshape(-1,3,3).astype(float)
    v=(v-np.asarray(m['center']))*p
    vol=a['volume']*p**3
    base=raster(v,vol)
    if base is None:return {}
    c,r=moments(base)
    if r<=1e-6:return {}
    scale=tr/r
    center=raster(v-c+tc,vol)
    both=raster((v-c)*scale+tc,vol*scale**3)
    if both is None or center is None:return {}
    return dict(box=mass.overlap(base,target),center=mass.overlap(center,target),
        radius=mass.overlap(both,target),shift=float(np.linalg.norm(tc-c)/STEP),scale=float(scale))


def choices(pool,feat,old):
    # Translation and uniform scale affect the comparison only. CAD output is unchanged.
    picks={'union':old}
    valid={k for k,f in feat.items() if f}
    for metric in ['box','center','radius','consensus']:
        picks[metric]=old
        if old not in valid:continue
        def delta(k):
            return np.array([feat[k][q]-feat[old][q] for q in ['box','center','radius']])
        best=0.
        for k in sorted(valid-{old}):
            d=delta(k)
            vis=pool[k]['score']-pool[old]['score']
            sil=pool[k]['reg']-pool[old]['reg']
            if metric=='consensus':
                if min(d)<-.01 or np.count_nonzero(d>.025)<2:continue
                gain=float(d@[.25,.25,.5])
            else:gain=feat[k][metric]-feat[old][metric]
            value=gain+.4*vis
            if gain>.035 and value>.03 and sil>=-.10 and vis>=-.12 and value>best:
                best=value
                picks[metric]=k
    return picks


def policy():
    return dict(n=60,source=[digest(p/'sealed.json') for p in PARENTS],
        hints=digest(SRC/'fields.json'),manifest=digest(MAN/'image_dev.jsonl'),retrieval=False,
        code={k:digest(Path(k)) for k in (Path(__file__).name,'no_retrieval_data64.py','no_retrieval_mass.py','center_probe.py')},
        primary='consensus vs union, delta Norm >=.005, positive lower paired CI, no lower Scale, Raw or valid single, zero high damage and zero scoring timeouts.',
        scoring='Use frozen per-program geometry scores in separate process only after selections locked.',
        controls='Box, centroid, centroid + RMS radius. Same pool, raw code, pose, pixels and gates. Consensus requires two improvements >.025, all >=-.01. All arms gain>.035, gain+.4*visual>.03, reg delta>=-.10, visual delta>=-.12.',
        rationale='Ignore rigid shift/scale only for reranking. No fitting to other objects. Retain prior when unavailable.')


def inputs(rows):
    r=read(SRC/'fields.json')
    assert r['protocol']==digest(SRC/'protocol.json') and r['fields']['original']==digest(HINT)
    assert r['order']==[q['id'] for q in rows] and len(rows)==len(set(r['order']))==60
    parents=[]
    for p in PARENTS:
        seal=read(p/'sealed.json')
        assert seal['protocol']==digest(p/'protocol.json') and set(seal['rows'])==set(r['order'])
        assert read(p/'protocol.json')['retrieval'] is False and read(p/'protocol.json')['hints']==r['weights']['original']
        parents.append(seal)
    return parents


def predict():
    rows=lines(MAN/'image_dev.jsonl')
    assert all(set(q)=={'images','id'} for q in rows)
    parents=inputs(rows)
    hints=np.load(HINT,allow_pickle=False)
    assert hints.shape==(60,64,64,64)
    pin(OUT/'protocol.json',policy())
    sig=digest(OUT/'protocol.json')
    mass.OUT=OUT
    bridge=mass.sandbox()
    def one(idx):
        row=rows[idx]
        i=row['id']
        path=OUT/'blind'/(i+'.json')
        if not path.exists():
            span=float(mass.cp.image_boxes(row['images'])[:,2:].max())
            target=hints[idx]
            tc,tr=moments(target)
            pool={}
            for p,seal in zip(PARENTS,parents):
                f=p/'blind'/(i+'.json')
                assert digest(f)==seal['rows'][i]
                q=read(f)
                assert q['protocol']==seal['protocol'] and q['id']==i
                if pool:assert q['arms']['union']==old
                old=q['arms']['union']
                for k,m in q['pool'].items():
                    assert sha(m['code'])==m['sha']
                    if k in pool:assert pool[k]['sha']==m['sha']
                    pool[k]=m
            feat={}
            for k,m in pool.items():
                f=OUT/'cache'/i/(m['sha']+'.json')
                if not f.exists():pin(f,measure(bridge,m,span,target,tc,tr))
                feat[k]=read(f)
            pin(path,dict(id=i,protocol=sig,feat=feat,choices=choices(pool,feat,old),
                hashes={k:m['sha'] for k,m in pool.items()}))
        assert read(path)['protocol']==sig
        return i,digest(path)
    done={}
    with ThreadPoolExecutor(10) as pool:
        for task in as_completed([pool.submit(one,j) for j in range(60)]):
            i,h=task.result()
            done[i]=h
            publish(OUT/'progress.json',dict(phase='select',n=len(done),pid=os.getpid()))
    pin(OUT/'sealed.json',dict(protocol=sig,rows=done))


def score():
    lock=read(OUT/'sealed.json')
    assert lock['protocol']==digest(OUT/'protocol.json') and read(OUT/'protocol.json')==policy()
    ids=sorted(lock['rows'])
    assert len(ids)==60
    rec={}
    for i in ids:
        f=OUT/'blind'/(i+'.json')
        assert digest(f)==lock['rows'][i]
        rec[i]=read(f)
    refs={i:{} for i in ids}
    sign=set()
    for p in PARENTS:
        meta=read(p/'summary.json')
        assert meta['seal']==digest(p/'sealed.json') and meta['scores']==digest(p/'paired.json')
        sign.add(meta['scoring'])
        for i,s in read(p/'paired.json').items():
            for k,m in s.items():
                if k in refs[i]:assert refs[i][k]==m
                refs[i][k]=m
    assert len(sign)==1 and all(set(rec[i]['hashes'])==set(refs[i]) for i in ids)
    def values(arm,k=NORM):return np.array([refs[i][rec[i]['choices'][arm]][k] for i in ids],float)
    orig=values('union')
    assert abs(orig.mean()-meta['arms']['union'][NORM])<1.e-8
    boot=np.random.default_rng(42).integers(60,size=(10000,60))
    table={}
    for arm in rec[ids[0]]['choices']:
        d=values(arm)-orig
        table[arm]=dict(**{k:float(values(arm,k).mean()) for k in FIELDS},timeouts=int(values(arm,'timeout').sum()),
            wins=int((d>1e-6).sum()),losses=int((d< -1e-6).sum()),high_hurt=int(((orig>=.78)&(d<-.08)).sum()),
            delta=float(d.mean()),ci95=np.quantile(d[boot].mean(axis=1),[.025,.975]).tolist())
    t=table['consensus']
    ok=t['delta']>=.005 and t['ci95'][0]>0 and not t['high_hurt'] and not t['timeouts'] and all(t[q]>=table['union'][q] for q in (SCALE,RAW,'valid_single'))
    changes=[]
    for i in ids:
        row=rec[i]
        if len(set(row['choices'].values()))>1:
            changes.append(dict(id=i[:8],keys=row['choices'],norm={a:refs[i][k][NORM] for a,k in row['choices'].items()}))
    pin(OUT/'changes.json',changes)
    pin(OUT/'summary.json',dict(arms=table,n=len(ids),primary_pass=ok,scoring=sign.pop(),seal=digest(OUT/'sealed.json'),
        choices=digest(OUT/'changes.json'),programs=sum(map(len,refs.values())),unusable=sum(not f for r in rec.values() for f in r['feat'].values()),
        oracle=float(np.mean([max(q[NORM] for q in r.values()) for r in refs.values()]))))
    publish(OUT/'progress.json',dict(phase='complete',n=60))


def check():
    g=np.zeros((64,64,64),np.float32)
    g[10:21,19:38,15:40]=1.
    c,r=moments(g)
    cn,rn=moments(np.roll(g,2,axis=0))
    np.testing.assert_allclose(cn-c,[2*STEP,0,0],atol=1e-6)
    assert abs(r-rn)<1.e-6
    pool={k:dict(score=.8,reg=.89) for k in ('base','alt')}
    feat={'base':dict(box=.62,center=.65,radius=.66),'alt':dict(box=.63,center=.69,radius=.78)}
    assert choices(pool,feat,'base')['consensus']=='alt'
    feat['alt']['box']=.5
    assert choices(pool,feat,'base')['consensus']=='base'
    print('mean, radius, consensus checks passed')
    inputs(lines(MAN/'image_dev.jsonl'))
    print('verified original prediction source and both candidate seals')


if __name__=='__main__':
    assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
    os.umask(0o077)
    if sys.argv[1:]==['check']:check()
    elif sys.argv[1:]==['score']:score()
    else:
        assert not sys.argv[1:]
        OUT.mkdir(parents=True,exist_ok=True)
        with (OUT/'driver.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (OUT/'sealed.json').exists():predict()
            if not (OUT/'summary.json').exists():subprocess.run([sys.executable,'-B',__file__,'score'],check=True)

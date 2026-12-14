"""Common-grid rank audit and fractional CAD reconstruction, with no external programs."""
import base64,fcntl,os,sys,subprocess
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import numpy as np
import cv2
from bench_manifest import RUN,MAN,read,digest,lines,publish
from iter2_joint import pin,sha,FIELDS,NORM,RAW,SCALE,BASE
from no_retrieval_fork import measure,cp
from no_retrieval_datum import targets,reframe
from no_retrieval_fit64 import predict as fine
from no_retrieval_data64 import occupancy,STEP
from no_retrieval_union import SOURCES,OUT as OLD,choose as original
from no_retrieval_thin_smoke import OUT as TESTS
from no_retrieval_spin_subvoxel import propose as spin
from no_retrieval_slabs import propose as slab
from iter2_wire import maps,distance
import no_retrieval_mass as mass

OUT=RUN/'no_retrieval/dev_common64_v1'
SCRIPTS=['no_retrieval_common.py','no_retrieval_union.py','no_retrieval_fit64.py','no_retrieval_data64.py',
         'no_retrieval_mass.py','no_retrieval_datum.py','no_retrieval_fork.py','iter2_wire.py','center_probe.py']
cv2.setNumThreads(1)


def interior(src):
    e,m=maps(src)
    return e & (cv2.erode(m,np.ones((5,5),np.uint8))>0)


def affinity(p,ref):
    if not p.any() and not ref.any():return None
    if not p.any() or not ref.any():return 0.
    def match(p,q):
        d=distance(p)[q]
        return float(np.mean(.5*np.exp(-d/3.)+.5*np.exp(-d/12.)))
    return .5*(match(p,ref)+match(ref,p))


def inner(ims,boxes,span,refs):
    px=span/np.max(boxes[:,2:])
    scores=[]
    for b,img,r in zip(boxes,ims,refs):
        x,y,w,h=cv2.boundingRect(maps(img)[1])
        if min(w,h)==0:return
        sx,sy=px*b[2:]/[w,h]
        dx,dy=127.5+px*b[:2]-[sx*(x+(w-1)/2),sy*(y+(h-1)/2)]
        p=cv2.warpAffine(interior(img).astype('float32'),np.array([[sx,0,dx],[0,sy,dy]]),(256,256))>.17
        q=affinity(p,r)
        if q is not None:scores.append(q)
    return float(np.mean(scores)) if scores else None


def assess(bridge,m,target,span,refs):
    try:
        res=bridge.sandbox_run(dict(exec_render=True,render_views=True,audit_projection=True,lattice=True,
                                    code=m['code'],cand_timeout=90),timeout=145)
    except bridge.OCCTCandidateError:return {}
    if not res.get('ok') or not res['report'].get('tri'):return {}
    rep=res['report']
    assert rep['valid_single'] and np.isclose(rep['volume'],m['fill']*np.prod(m['dimensions']),rtol=1.e-4)
    px=span/m['span']
    v=np.frombuffer(base64.b64decode(rep['tri']),'<f4').reshape(-1,3,3).astype(float)
    v=(v-np.array(m['center']))*px
    if abs(v).max()>STEP*32:return {}
    x,odd=occupancy(v,2)
    expected=rep['volume']*(px/STEP)**3
    if odd>80 or expected<=0 or abs(x.sum()/expected-1)>.12:
        x,odd=occupancy(v,4)
        if odd>240 or expected<=0 or abs(x.sum()/expected-1)>.12:return {}
    x=np.clip(x,0.,1.)
    coarse,odd=mass.fraction(v)
    if odd>80 or abs(coarse.sum()*8/expected-1)>.12:return {}
    t=target.reshape(32,2,32,2,32,2).mean((1,3,5))
    inw=inner([base64.b64decode(p) for p in res['pngs_b64']],np.asarray(rep['boxes']),span,refs)
    return dict(full=mass.overlap(x,target),low=mass.overlap(np.clip(coarse,0.,1.),t),
                inside=inw,ratio=float(expected/target.sum()))


def rank(pool,features,prior,extra):
    arms={'union':prior}
    for tag,grid,include in [('common','low',False),('fine','full',False),('inner','full',False),
                              ('thin_only','low',True),('expanded','full',True),('all','full',True)]:
        records=[]
        if grid not in features['anchor']:
            arms[tag]=prior
            continue
        for k,f in features.items():
            if k=='anchor' or grid not in f or (not include and k in extra):continue
            a,b=pool[k],pool['anchor']
            d=f[grid]-features['anchor'][grid]
            v=a['score']-b['score']
            s=a['reg']-b['reg']
            if s<=-.020 or v<=-.025 or d<=.025 or v+.30*d<=.018:continue
            gain=v+.30*d
            if tag in ('inner','all') and f['inside'] is not None and features['anchor']['inside'] is not None:
                gain+=.30*(f['inside']-features['anchor']['inside']-(a['wire']-b['wire']))
            records.append((k,gain))
        arms[tag]=max(records,key=lambda kv:kv[1])[0] if records else 'anchor'
    if any(not f for k,f in features.items() if k not in extra):
        for tag in arms:arms[tag]=prior
    return arms


def reconstruct(bridge,row,objs,h):
    i=row['id']
    old=original(objs)['union']
    base=objs['p32']['pool']['C']
    pool={'anchor':objs['p32']['pool']['anchored']}
    keys={pool['anchor']['sha']:'anchor'}
    def put(k,m):
        assert m['sha']==sha(m['code'])
        if m['sha'] not in keys:
            pool[k]=m
            keys[m['sha']]=k
    for tag,rec in objs.items():
        for name,m in rec['pool'].items():
            if name not in ['C','anchored']:put(tag+'_'+name,m)
    prior=keys[objs[old[0]]['pool'][old[1]]['sha']]
    before=set(pool)
    tried=[]
    for family,propose in [('slab',slab),('spin',spin)]:
        for j,t in enumerate(propose(h,STEP)):
            key=family+str(j)
            tried.append(key)
            m=measure(bridge,row,t['code'],False)
            if not m or m['span']<=0:continue
            ratio,ex,center=targets(base,m)
            a=measure(bridge,row,reframe(m,ratio,center['anchor_span']))
            if a and np.allclose(a['dimensions'],ex,rtol=1e-4,atol=1e-6) and np.allclose(a['center'],center['anchor_span'],atol=1.e-5*max(ex)):
                put(key,a)
    extra=set(pool)-before
    span=float(cp.image_boxes(row['images'])[:,2:].max())
    refs=[interior(f) for f in row['images']]
    feat={}
    for k,m in pool.items():
        f=OUT/'cache'/i/(m['sha']+'.json')
        if not f.exists():pin(f,assess(bridge,m,h,span,refs))
        feat[k]=read(f)
    return dict(id=i,pool=pool,features=feat,arms=rank(pool,feat,prior,extra),new=sorted(extra),tried=tried)


def predict():
    rows=lines(MAN/'image_dev.jsonl')
    assert len(rows)==60 and all(set(r)=={'images','id'} for r in rows)
    parents=read(OLD/'sealed.json')
    src={}
    for tag,p in SOURCES.items():
        assert digest(p/'sealed.json')==parents['parents'][tag]
        s=read(p/'sealed.json')
        assert s['protocol']==digest(p/'protocol.json') and not read(p/'protocol.json')['retrieval']
        assert set(s['rows'])=={r['id'] for r in rows}
        src[tag]=s['rows']
    tests=read(TESTS/'summary.json')
    assert tests['n']==12 and all(t['ok'] for t in tests['trials'])
    assert all(digest(Path(s))==h for s,h in tests['files'].items())
    hints,w=fine(rows)
    assert hints.shape==(60,64,64,64) and np.isfinite(hints).all()
    mass.OUT=OUT
    bridge=mass.sandbox()
    pin(OUT/'protocol.json',dict(retrieval=False,n=60,parents=digest(OLD/'sealed.json'),hints=w,
        worker=digest(OUT/'sandbox/cad_worker_a6000.py'),smoke=digest(TESTS/'summary.json'),
        scripts={p:digest(Path(p)) for p in SCRIPTS},
        primary='Expanded vs locked union: common 64-cubed comparison + fractional plate and spin programs.',
        rule='Paired Norm gain >=.005, raw/scale means not lower, no validity loss or timeouts, no high harm on baseline Norm >=.78 and loss>.08.',
        controls='common uses common downsampled material, fine uses native grid, inner reranks eligible items only, thin_only is common plus fractional.'))
    sig=digest(OUT/'protocol.json')
    def one(j):
        row=rows[j]
        i=row['id']
        path=OUT/'blind'/(i+'.json')
        if not path.exists():
            objs={}
            for k,p in SOURCES.items():
                f=p/'blind'/(i+'.json')
                assert digest(f)==src[k][i]
                objs[k]=read(f)
            assert original(objs)==parents['rows'][i]
            pin(path,dict(protocol=sig,**reconstruct(bridge,row,objs,hints[j])))
        assert read(path)['protocol']==sig
        return i,digest(path)
    done={}
    with ThreadPoolExecutor(12) as ex:
        for f in as_completed([ex.submit(one,j) for j in range(60)]):
            i,h=f.result()
            done[i]=h
            publish(OUT/'progress.json',dict(n=len(done),phase='predict',pid=os.getpid()))
    pin(OUT/'sealed.json',dict(rows=done,protocol=sig))

def score():
    lock=read(OUT/'sealed.json')
    assert lock['protocol']==digest(OUT/'protocol.json') and len(lock['rows'])==60
    protocol=read(OUT/'protocol.json')
    assert protocol['scripts']=={p:digest(Path(p)) for p in SCRIPTS}
    records={}
    for i,h in lock['rows'].items():
        f=OUT/'blind'/(i+'.json')
        assert digest(f)==h
        rec=read(f)
        assert rec['id']==i and rec['protocol']==lock['protocol']
        assert all(sha(m['code'])==m['sha'] for m in rec['pool'].values())
        records[i]=rec
    from score_stage import p1
    fp=''.join(digest(p1.LEGACY/k) for k in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==read(BASE/'metrics/C.json')['scoring_implementation']
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    assert set(refs)==set(records)
    meta=read(OLD/'summary.json')
    assert protocol['parents']==meta['seal']==digest(OLD/'sealed.json')
    history={}
    for tag,p in SOURCES.items():
        assert digest(p/'paired.json')==meta['scores'][tag] and read(p/'summary.json')['scoring']==fp
        scores=read(p/'paired.json')
        src=read(p/'sealed.json')
        assert digest(p/'sealed.json')==read(OLD/'sealed.json')['parents'][tag]
        for i in records:
            path=p/'blind'/(i+'.json')
            assert digest(path)==src['rows'][i]
            for key,m in read(path)['pool'].items():
                history[i,m['sha']]=scores[i][key]
    def one(i):
        row=records[i]
        scores={}
        for k,m in row['pool'].items():
            if k not in row['new']:
                scores[k]=history[i,m['sha']]
                continue
            ref=refs[i]
            path=Path(ref['step_path'])
            assert path.resolve()==Path('/data/lzh/rsi/readonly_eval/splits/dev_steps')/(i+'.step') and digest(path)==ref['step_sha256']
            out=OUT/'scores'/(sha(ref['step_sha256']+fp+m['code'])+'.json')
            if not out.exists():
                q=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+m['code']+'\n```',base64.b64encode(path.read_bytes()).decode())
                pin(out,dict(**{a:q[a] for a in FIELDS},timeout=bool(q.get('scoring_timeout') or q.get('status')=='scoring_timeout')))
            scores[k]=read(out)
        assert all(0<=m[f]<=1.000001 for m in scores.values() for f in FIELDS)
        return i,scores
    ids=sorted(records)
    with ThreadPoolExecutor(9) as ex:paired=dict(ex.map(one,ids))
    pin(OUT/'paired.json',paired)
    pick={tag:[records[i]['arms'][tag] for i in ids] for tag in records[ids[0]]['arms']}
    pick['old_best']=[max((k for k in paired[i] if k not in records[i]['new']),key=lambda k:paired[i][k][NORM]) for i in ids]
    pick['new_best']=[max(paired[i],key=lambda k:paired[i][k][NORM]) for i in ids]
    def value(a,k=NORM):return np.array([paired[i][key][k] for i,key in zip(ids,pick[a])],float)
    b=value('union')
    assert abs(b.mean()-meta['arms']['union'][NORM])<1e-8
    boot=np.random.default_rng(42).integers(60,size=(10000,60))
    table={}
    for a in pick:
        x=value(a)
        d=x-b
        table[a]=dict(**{f:float(value(a,f).mean()) for f in FIELDS},timeouts=int(value(a,'timeout').sum()),
            delta=float(d.mean()),ci95=np.quantile(d[boot].mean(1),[.025,.975]).tolist(),
            wins=int((d>1e-6).sum()),losses=int((d< -1e-6).sum()),major=int(((b>=.78)&(d<-.08)).sum()),
            used=sum(key in records[i]['new'] for i,key in zip(ids,pick[a])))
    s=table['expanded']
    ok=s['delta']>=.005 and not s['timeouts'] and not s['major'] and all(s[k]>=table['union'][k] for k in (RAW,SCALE,'valid_single'))
    pin(OUT/'changes.json',[dict(id=i[:8],name={a:p[j] for a,p in pick.items()},norm={a:float(value(a)[j]) for a in pick}) for j,i in enumerate(ids)])
    pin(OUT/'summary.json',dict(n=60,primary_pass=ok,arms=table,protocol=lock['protocol'],seal=digest(OUT/'sealed.json'),
        scores=digest(OUT/'paired.json'),changes=digest(OUT/'changes.json'),scoring=fp,programs=sum(len(p) for p in paired.values()),
        feature_fallback=sum(any(not f and k not in r['new'] for k,f in r['features'].items()) for r in records.values()),
        attempts=sum(len(r['tried']) for r in records.values()),added=sum(len(r['new']) for r in records.values())))
    publish(OUT/'progress.json',dict(phase='complete',n=len(records)))


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    OUT.mkdir(exist_ok=True,parents=True)
    if sys.argv[1:]==['score']:score()
    else:
        with (OUT/'driver.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (OUT/'sealed.json').exists():predict()
            subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'score'],check=True)

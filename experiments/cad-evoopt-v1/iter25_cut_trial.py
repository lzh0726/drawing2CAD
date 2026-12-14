"""Development-only single-operation rollback. Freeze image choices before scoring any change."""
import base64,fcntl,os,time
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from bench_manifest import RUN,MAN,digest,lines,read,publish
from iter2_joint import BASE,FIELDS,NORM,SCALE,RAW,sha,pin
from iter2_rank import cp
from iter6_rgb import registered,gray,color,OUT as COLOR
from iter7_field import FIT,CHECK
from iter9_selective import summary
from iter25_cut_screen import programs
from iter25_cut_local import variants

OUT=RUN/'iteration2/cut_local_dev'
PREV=OUT.parent/'pose_agreement_dev'
cv2.setNumThreads(1)


def state(phase,n=0):
    publish(OUT/'state.json',dict(n=n,phase=phase,at=time.time(),pid=os.getpid(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def channels(g):
    ink=np.stack([np.exp(-cv2.distanceTransform((v>32).astype('uint8'),cv2.DIST_L2,5)/2) for v in g])
    return np.stack([g.astype(np.float32)/255,ink],axis=-1)


def photo(ref,old,new):
    # All pictures use a common scale across the eight views. Changed region is target-independent.
    mask=np.abs(new-old).max(3)>.045
    region=np.stack([cv2.dilate(m.astype('uint8'),np.ones((5,5),np.uint8)) for m in mask])
    count=region.sum((1,2))
    active=count>=64
    def loss(x):
        v=np.abs(ref-x).mean(3)
        return v.mean((1,2)),(v*region).sum((1,2))/count.clip(1)
    full0,local0=loss(old)
    full1,local1=loss(new)
    gain=(local0-local1)/(local0+.02)
    good=active[FIT]
    held=active[CHECK]
    return dict(global_gain=float((full0-full1).mean()),fit=float(gain[FIT][good].mean()) if good.any() else 0.,
        support=int(((gain[FIT]>.03)&good).sum()),active=int(good.sum()),held=int(held.sum()),
        check=float(gain[CHECK][held].mean()) if held.any() else 0.)


def choice(rows):
    usable=[j for j,r in enumerate(rows) if r['status']=='ok']
    direct=max(usable,key=lambda j:rows[j]['global_gain'],default=None)
    if direct is not None and rows[direct]['global_gain']<=0:direct=None
    fit=[j for j in usable if rows[j]['fit']>=.06 and rows[j]['support']>=3]
    local=max(fit,key=lambda j:rows[j]['fit'],default=None)
    if local is not None and (not rows[local]['held'] or rows[local]['check']<0):local=None
    return dict(global_image=direct,local=local)


def check_shape(a,b):
    old=np.array(a['dimensions']+a['center'],float)
    new=np.array(b['dimensions']+b['center'],float)
    if not np.allclose(old,new,atol=max(old[:3])*1.e-5,rtol=0):return 'box_changed'
    if not b['volume']>a['volume']*1.001:return 'no_gain'
    return 'ok'


def render(bridge,code,boxes,cal):
    try:
        result=bridge.sandbox_run(dict(exec_render=True,code=code,render_views=True,
            audit_projection=True,cand_timeout=90),timeout=135)
    except bridge.OCCTCandidateError:return None
    if not result.get('ok') or not result['report']['valid_single']:return None
    r=result['report']
    pics=np.stack([cv2.imdecode(np.frombuffer(base64.b64decode(x,validate=True),np.uint8),cv2.IMREAD_COLOR)
                   for x in result['pngs_b64']])
    return r,channels(gray(color(registered(pics,np.array(r['boxes']),boxes),cal)))


def blind(bridge,img,src,options,cal):
    if not options:return []
    paths=img['images']
    boxes=cp.image_boxes(paths)
    ref=channels(gray(np.stack([cv2.imread(p,cv2.IMREAD_COLOR) for p in paths])))
    base=render(bridge,src,boxes,cal)
    trials=[]
    for kind,code in options:
        row=dict(kind=kind,sha=sha(code),status='base_failed')
        if base is not None:
            trial=render(bridge,code,boxes,cal)
            row['status']=check_shape(base[0],trial[0]) if trial is not None else 'invalid'
            if row['status']=='ok':row.update(photo(ref,base[1],trial[1]))
        trials.append(row)
    return trials


def run():
    rows,proof=programs()
    assert digest(MAN/'image_dev.jsonl')==read(RUN/'iteration2/render_dev/protocol.json')['queries']
    assert digest(COLOR/'calibration.json')==read(COLOR/'report.json')['calibration']
    images={r['id']:r for r in lines(MAN/'image_dev.jsonl')}
    options={i:variants(src) for i,_,src in rows}
    ids=sorted(options)
    assert len(ids)==len(rows)==len(images)==60 and images.keys()==options.keys()
    cp.OUT=OUT
    bridge=cp.sandbox()
    pin(OUT/'protocol.json',dict(sources=proof,queries=digest(MAN/'image_dev.jsonl'),
        calibration=digest(COLOR/'calibration.json'),primary='local',gate='Norm +.010; CI>0; Raw/Scale/single nondecrease; no timeouts',
        scripts={str(p):digest(p) for p in (Path(__file__),Path('iter25_cut_screen.py'),Path('iter25_cut_local.py'),
            OUT/'sandbox/cad_worker_a6000.py',OUT/'sandbox/cad_worker_bridge.py')}))
    cal=read(COLOR/'calibration.json')
    def one(row):
        i,arm,src=row
        path=OUT/'blind'/(i+'.json')
        if not path.exists():
            trials=blind(bridge,images[i],src,options[i],cal)
            pin(path,dict(arm=arm,old=sha(src),trials=trials,chosen=choice(trials)))
        r=read(path)
        assert r['old']==sha(src) and [v['sha'] for v in r['trials']]==[sha(c) for _,c in options[i]]
        assert choice(r['trials'])==r['chosen']
        return i,r
    blind_rows={}
    with ThreadPoolExecutor(4) as pool:
        for i,r in pool.map(one,rows):
            blind_rows[i]=r
            state('blind',len(blind_rows))
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),rows={i:digest(OUT/'blind'/(i+'.json')) for i in ids}))
    from score_stage import p1
    fp=''.join(digest(p1.LEGACY/j) for j in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    previous=read(PREV/'report.json')
    assert fp==previous['scoring']==read(BASE/'metrics/C.json')['scoring_implementation']
    assert digest(PREV/'paired.json')==previous['pairs']
    incumbent={i:r['combined'] for i,r in read(PREV/'paired.json').items()}
    assert incumbent.keys()==images.keys() and abs(np.mean([v[NORM] for v in incumbent.values()])-.6955266195398547)<1e-8
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    assert refs.keys()==images.keys()
    def score(ij):
        i,j=ij
        ref=refs[i]
        code=options[i][j][1]
        path=OUT/'scores'/(sha(ref['step_sha256']+fp+code)+'.json')
        if not path.exists():
            src=Path(ref['step_path'])
            assert digest(src)==ref['step_sha256']
            m=p1.transport.metric(p1.runtime,p1.bridge,'\x60\x60\x60python\n'+code+'\n\x60\x60\x60',base64.b64encode(src.read_bytes()).decode())
            pin(path,dict(**{f:m[f] for f in FIELDS},timeout=m.get('status')=='scoring_timeout'))
        return i,j,read(path)
    scores={i:{None:incumbent[i]} for i in ids}
    jobs=[(i,j) for i in ids for j,r in enumerate(blind_rows[i]['trials']) if r['status']=='ok']
    state('scoring',0)
    with ThreadPoolExecutor(4) as pool:
        for n,(i,j,m) in enumerate(pool.map(score,jobs),1):
            scores[i][j]=m
            state('scoring',n)
    pairs={}
    for i in ids:
        r=blind_rows[i]
        best=max((j for j,m in scores[i].items() if m['valid_single']),key=lambda j:scores[i][j][NORM],default=None)
        pairs[i]=dict(base=incumbent[i],**{k:scores[i][j] for k,j in r['chosen'].items()},oracle=scores[i][best])
    pin(OUT/'paired.json',pairs)
    def values(key,f):return np.array([pairs[i][key][f] for i in ids],float)
    methods={k:{f:summary(values('base',f),values(k,f)) for f in FIELDS} for k in ('global_image','local','oracle')}
    changed={k:sum(blind_rows[i]['chosen'][k] is not None for i in ids) for k in ('global_image','local')}
    timeouts=sum(scores[i][j]['timeout'] for i,j in jobs)
    primary=methods['local']
    passed=primary[NORM]['delta']>=.010 and primary[NORM]['ci95'][0]>0 and not timeouts
    passed=passed and all(primary[f]['delta']>=0 for f in [RAW,SCALE,'valid_single'])
    pin(OUT/'report.json',dict(status='completed',n=len(ids),changed=changed,
        editable=sum(bool(v) for v in options.values()),eligible=len(set(i for i,j in jobs)),trials=len(jobs),
        outcomes=dict(Counter(t['status'] for r in blind_rows.values() for t in r['trials'])),
        methods=methods,timeouts=timeouts,passed=passed,scoring=fp,protocol=digest(OUT/'protocol.json'),
        seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json')))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'run.lock').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            state('start')
            run()
            state('completed',60)
        except Exception:
            state('attention_required')
            raise

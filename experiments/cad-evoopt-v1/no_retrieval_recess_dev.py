"""Sanity checks and additive Dev60 blind-recess ablation, independent of frozen validation."""
import base64
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from bench_manifest import MAN,RUN,read,lines,digest,publish
from iter2_joint import pin,sha,FIELDS,NORM,RAW,SCALE
from iter27_planes import SCREEN
from iter30_circles import build
from no_retrieval_fork import cp,measure
from no_retrieval_response import rows_and_records,SOURCE,SOURCES,choose
from no_retrieval_recess import find

OUT=RUN/'no_retrieval/dev_recess_v1'


def gray(images):
    return np.stack([cv2.imread(str(f),0) for f in images])


def controls():
    src=RUN/'no_retrieval/cavity_controls_v1'
    cache=Path('/data/lzh/cache/cad_evoopt_v1/no_retrieval/cavity_controls_v1')
    keys={tuple(digest(f) for f in sorted(d.glob('*.png'))):d for d in cache.iterdir() if d.is_dir()}
    cases=read(src/'design.json')['cases']
    assert len(cases)==36
    def one(c):
        paths=sorted(keys[tuple(c['inputs'])].glob('*.png'))
        assert len(paths)==8 and [digest(f) for f in paths]==c['inputs']
        pred=find(gray(paths))
        return dict(features=[{k:v for k,v in p.items() if k!='mask'} for p in pred],
                    span=float(cp.image_boxes(paths)[:,2:].max()))
    with ThreadPoolExecutor(5) as pool:results=list(pool.map(one,cases))
    pin(OUT/'controls.json',dict(results=results,source=digest(src/'design.json')))
    # Compare to analytic depth only once predictions are frozen.
    errs=[]
    stats={}
    for c,v in zip(cases,results):
        axis=c['axis']
        group=c['group']
        tag=group if group!='width' else ('wide' if c['larger_void'] else 'narrow')
        rec=stats.setdefault(tag,dict(n=0,detected=0,correct_direction=0))
        rec['n']+=1
        if not v['features']:continue
        rec['detected']+=1
        p=v['features'][0]
        if p['axis']==axis and p['sign']==1:
            rec['correct_direction']+=1
            if tag not in ('shallow','wide'):continue
            extent=np.array([82.,62.,36.])
            extent[[axis,2]]=extent[[2,axis]]
            truth=23 if tag=='wide' else (12 if c['larger_void'] else 4)
            mm=p['depth']*np.max(abs(SCREEN)@extent)/v['span']
            errs.append(abs(float(mm)-truth))
    pin(OUT/'control_summary.json',dict(n=36,groups=stats,errors=len(errs),mae=float(np.mean(errs)) if errs else None,
        max_error=max(errs,default=None),seal=digest(OUT/'controls.json')))


def cut(start,p,step):
    a=p['axis']
    mid=np.array(start['center'],float)
    h=p['depth']*.5+1
    mid[a]+=step*p['sign']*(p['h']+2-h)
    code=build(p['mask'],a,h,step,mid)
    if not code:return
    stock='body = result.val() if isinstance(result,cq.Workplane) else result'
    return (start['code']+'\nimport cadquery as cq\n'+stock+'\n'+code+
            'result = body.cut(result.val())\n')


def predict():
    pin(OUT/'protocol.json',dict(n=60,baseline=digest(SOURCE/'sealed.json'),retrieval=False,man=digest(MAN/'image_dev.jsonl'),
        files={n:digest(Path(n)) for n in ('no_retrieval_recess.py','no_retrieval_recess_dev.py','iter30_circles.py',
            'no_retrieval_response.py','no_retrieval_fork.py')},
        method='One-sided opening plane consensus; accept visible bottom in >=3 cameras. Up to four boolean cuts per case, choose one. All other cases keep the original.',
        primary='guarded vs prior union. Norm +.005, no loss in Scale/Raw/valid and no high hurt; report raw edit as secondary.',
        controls='No training. Ordered eight-file SHA, synthetic cavity tests only, no test images.'))
    controls()
    rows,obs=rows_and_records()
    cp.OUT=OUT
    bridge=cp.sandbox()
    def one(row):
        i=row['id']
        f=OUT/'blind'/(i+'.json')
        t,k=choose(obs[i])['union']
        old=obs[i][t]['pool'][k]
        if not f.exists():
            g=gray(row['images'])
            step=float(old['span']/cp.image_boxes(row['images'])[:,2:].max())
            half=np.array(old['dimensions'])/(2*step)
            proposed=find(g,half)+find(g)
            candidates=[]
            changes=[]
            seen=set()
            for p in proposed:
                feat=(p['axis'],p['sign'],p['depth'],*p['box'])
                if feat in seen:continue
                seen.add(feat)
                code=cut(old,p,step)
                if not code:continue
                q=measure(bridge,row,code)
                if not q:continue
                ratio=float(q['fill']*np.prod(q['dimensions'])/(old['fill']*np.prod(old['dimensions'])))
                if not .50<ratio<.99995:continue
                changes.append(dict(axis=p['axis'],sign=p['sign'],d=p['depth'],area=p['area'],material=ratio,
                    image_delta=q['score']-old['score'],sil_delta=q['reg']-old['reg'],wire_delta=q['wire']-old['wire']))
                candidates.append(q)
                if len(candidates)>=4:break
            winner=max(candidates,key=lambda r:r['score'],default=old)
            ok=winner['score']>old['score']+.002 and winner['reg']>=old['reg']-.005 and winner['wire']>old['wire']+.002
            pin(f,dict(id=i,previous=old['sha'],source=[t,k],code=winner['code'],selected=winner['sha'],
                changed=old['sha']!=winner['sha'],accept=bool(ok),detected=bool(proposed),changes=changes))
        assert read(f)['previous']==old['sha']
        return i,digest(f)
    with ThreadPoolExecutor(6) as pool:
        done=dict(pool.map(one,rows))
    assert len(done)==60
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),rows=done))


def score():
    lock=read(OUT/'sealed.json')
    assert lock['protocol']==digest(OUT/'protocol.json') and len(lock['rows'])==60
    rec={}
    for i,h in lock['rows'].items():
        f=OUT/'blind'/(i+'.json')
        assert digest(f)==h
        rec[i]=read(f)
        assert sha(rec[i]['code'])==rec[i]['selected']
    from score_stage import p1
    fp=''.join(digest(p1.LEGACY/k) for k in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={v['id']:v for v in lines(MAN/'bench_refs.jsonl') if v['split']=='dev'}
    assert set(rec)==set(refs)
    known={}
    for t,p in SOURCES.items():
        info=read(p/'summary.json')
        assert info['scoring']==fp and info['results_sha256']==digest(p/'paired.json')
        known[t]=read(p/'paired.json')
    results={}
    for i,r in rec.items():
        t,k=r['source']
        old=known[t][i][k]
        new=old
        if r['changed']:
            step=Path(refs[i]['step_path'])
            assert digest(step)==refs[i]['step_sha256']
            m=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+r['code']+'\n```',base64.b64encode(step.read_bytes()).decode())
            new=dict(**{k:m[k] for k in FIELDS},timeout=bool(m.get('scoring_timeout') or m.get('status')=='scoring_timeout'))
        results[i]=dict(prior=old,raw_cut=new,guarded=new if r['accept'] else old)
    pin(OUT/'paired.json',results)
    def v(a,k=NORM):return np.array([results[i][a][k] for i in sorted(results)],float)
    boot=np.random.default_rng(42).integers(60,size=(10000,60))
    tab={}
    for a in ('prior','raw_cut','guarded'):
        d=v(a)-v('prior')
        tab[a]=dict(**{k:float(v(a,k).mean()) for k in FIELDS},delta=float(d.mean()),
            ci95=np.quantile(d[boot].mean(1),[.025,.975]).tolist(),high_hurt=int(((v('prior')>=.78)&(d<-.08)).sum()),
            wins=int((d>1e-6).sum()),losses=int((d< -1e-6).sum()),timeouts=int(v(a,'timeout').sum()))
    assert abs(tab['prior'][NORM]-read(SOURCE/'summary.json')['arms']['union'][NORM])<1e-7
    m=tab['guarded']
    ok=m['delta']>=.005 and not m['high_hurt'] and not m['timeouts'] and all(m[k]>=tab['prior'][k] for k in (SCALE,RAW,'valid_single'))
    pin(OUT/'summary.json',dict(n=60,arms=tab,passed=ok,detected=sum(r['detected'] for r in rec.values()),
        cut=sum(r['changed'] for r in rec.values()),accepted=sum(r['accept'] for r in rec.values()),
        controls=read(OUT/'control_summary.json'),seal=digest(OUT/'sealed.json'),paired=digest(OUT/'paired.json')))


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    OUT.mkdir(exist_ok=True,parents=True)
    if sys.argv[1:]==['score']:score()
    else:
        with (OUT/'driver.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (OUT/'sealed.json').exists():predict()
            subprocess.run([sys.executable,'-Bu',str(Path(__file__).resolve()),'score'],check=True)

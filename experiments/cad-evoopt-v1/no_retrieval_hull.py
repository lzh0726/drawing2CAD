"""Blind Dev60 paired probe. Derive local error maps only from the input and its own program."""
import base64
from concurrent.futures import ThreadPoolExecutor,as_completed
import fcntl
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import run_final500 as driver
from bench_manifest import MAN, RUN, digest, lines, read, write, publish

SRC=RUN/'no_retrieval/dev_fork_v1'
OUT=RUN/'no_retrieval/dev_hull_v1'
driver.F=OUT
driver.ENGINE=OUT/'service.json'
driver.SCRIPT=Path(__file__).resolve()
ARMS=('repeat','hull')
SYSTEM=('Reconstruct the given part as a single valid solid. Return one complete stand-alone Python code block '
        'using import cadquery as cq and assigning result. Do not use files or export. '
        'Only edit geometry that the supplied views support.')
COMMON=('Images 1-8 are target orthographic views from (+-+),(--+),(-++),(+++),(++-),(+--),(---),(-+-) '
        'in XYZ, with Z up. Image 9 shows the current code rendered in the same order. '
        'Keep the overall scale, original coordinate system and well matched features. Do not remove hidden material '
        'without positive evidence from the original views. If no change is supported, return the original program.')
MODES=('Repair the dominant geometric mismatch, changing only the responsible operation or dimension.',
       'Check whether the starting profile or sweep axis is wrong and rebuild the main feature if needed. Then preserve secondary features.')
TEMPS=(.25,.55)


def hull(masks):
    import cv2
    import numpy as np
    from iter27_planes import SCREEN
    x=np.arange(-143,144,2,dtype=np.float32)
    coords=np.arange(len(x),dtype=np.int16)
    # A voxel can be occupied only if it projects inside every silhouette.
    i,j,k=[u.ravel() for u in np.meshgrid(coords,coords,coords,indexing='ij')]
    for screen,mask in zip(SCREEN,masks):
        a,b,c=x[i],x[j],x[k]
        u,v=[np.floor(128+r[0]*a+r[1]*b+r[2]*c).astype(np.int16) for r in screen.astype(np.float32)]
        ok=(u>=0)&(v>=0)&(u<256)&(v<256)
        ok[ok]=cv2.dilate(mask,np.ones((3,3),np.uint8))[v[ok],u[ok]].astype(bool)
        i,j,k=i[ok],j[ok],k[ok]
    occ=np.zeros((len(x),)*3,bool)
    occ[i,j,k]=True
    return [occ.any(axis=t).T[::-1] for t in (2,1,0)]


def diagram(ref,pred):
    import cv2
    import numpy as np
    panels=[]
    for xy,a,b in zip(('XY','XZ','YZ'),ref,pred):
        img=np.full((*a.shape,3),255,np.uint8)
        img[a&b]=(150,150,150)
        img[a&~b]=(225,105,10)
        img[~a&b]=(10,60,225)
        frame=cv2.resize(img,(336,336),interpolation=cv2.INTER_NEAREST)
        label=np.full((36,336,3),250,np.uint8)
        cv2.putText(label,f'{xy[0]} right, {xy[1]} up',(62,25),cv2.FONT_HERSHEY_SIMPLEX,.72,(20,20,20),2)
        panels.append(np.vstack([label,frame]))
    return cv2.imencode('.png',np.hstack(panels))[1].tobytes()


def prepare(row,original,bridge,folder):
    import cv2
    import numpy as np
    from iter2_rank import target, mask
    from vista_judge import rgb
    result=bridge.sandbox_run(dict(exec_render=True,code=original['code'],render_views=True,
        audit_projection=True,cand_timeout=100),timeout=145)
    assert result.get('ok') and result['report']['valid_single']
    boxes=np.asarray(result['report']['boxes'])
    dest,refs=target(tuple(row['images']))
    unit=float(dest[:,2:].max()/boxes[:,2:].max())
    px=[]
    rendered=[]
    for box,data in zip(boxes,result['pngs_b64']):
        raw=base64.b64decode(data)
        m=mask(raw)
        x,y,w,h=cv2.boundingRect(m)
        sx,sy=unit*box[2:]/[w,h]
        dx,dy=127.5+unit*box[:2]-[sx*(x+(w-1)/2),sy*(y+(h-1)/2)]
        mat=np.array([[sx,0,dx],[0,sy,dy]])
        px.append(cv2.warpAffine(m,mat,(256,256),flags=cv2.INTER_NEAREST))
        rendered.append(cv2.warpAffine(np.asarray(rgb(raw))[:,:,::-1],mat,(256,256),borderValue=(255,255,255)))
    check=np.mean([np.count_nonzero(a&b)/np.count_nonzero(a|b) for a,b in zip(refs,px)])
    assert abs(check-original['reg'])<1e-6
    grid=np.vstack([np.hstack(rendered[:4]),np.hstack(rendered[4:])])
    write(folder/'current.png',cv2.imencode('.png',grid)[1].tobytes(),immutable=True)
    write(folder/'hull.png',diagram(hull(refs),hull(px)),immutable=True)


def winner(pool,origin,keys):
    base=pool[origin]
    good=[k for k in keys if k in pool and pool[k]['reg']>=base['reg']-.015
          and pool[k]['score']>base['score']+.010 and abs(pool[k]['fill']-base['fill'])<.20
          and .90<=pool[k]['span']/base['span']<=1.10]
    return max(good,key=lambda k:pool[k]['score'],default=origin)


def predict():
    from iter2_joint import pin,sha
    from evo_search import Search
    from no_retrieval_fork import cp,measure
    driver.check_source()
    seal=read(SRC/'sealed.json')
    proto=read(SRC/'protocol.json')
    assert digest(SRC/'protocol.json')==seal['protocol'] and proto['retrieval'] is False
    rows=lines(MAN/'image_dev.jsonl')
    assert len(rows)==len(seal['rows'])==60 and set(seal['rows'])=={r['id'] for r in rows}
    assert all(set(r)=={'id','images'} and len(r['images'])==8 for r in rows)
    cp.OUT=OUT
    bridge=cp.sandbox()
    search={k:Search(SimpleNamespace(run=OUT/k,model=driver.MODEL),[]) for k in ARMS}
    for s in search.values():
        s.preamble=''
        s.system=SYSTEM
    assert all(s.endpoint.startswith('http://127.0.0.1:18080/') for s in search.values())
    pin(OUT/'protocol.json',dict(dataset='Dev-Evolve 60',retrieval=False,model=driver.MODEL,lora=False,
        manifest=digest(MAN/'image_dev.jsonl'),parent=digest(SRC/'sealed.json'),
        budgets=dict(calls=2,temps=list(TEMPS),output_cap_per_call=8192,reasoning='low',seed='same hash of PNG hashes and branch'),
        arms=list(ARMS),primary='guarded (hull) vs repeat, same incumbent and selection gates',
        reference='C',decision='Explore further only if paired Norm >= +0.005 vs repeat and Raw >= repeat; direct program metrics include failures.',
        files={n:digest(Path(n)) for n in ('no_retrieval_hull.py','no_retrieval_audit.py','no_retrieval_fork.py',
               'evo_search.py','iter27_planes.py','iter2_rank.py','iter2_wire.py','service.py')}))
    protocol=digest(OUT/'protocol.json')
    data={}
    def setup(row):
        i=row['id']
        file=SRC/'blind'/(i+'.json')
        assert digest(file)==seal['rows'][i]
        old=read(file)
        source=old['arms']['guarded']
        origin=old['pool'][source]
        h=[digest(Path(f)) for f in row['images']]
        assert h==proto['inputs'][i]['pixels'] and sha(origin['code'])==origin['sha']
        token=sha(''.join(h))
        folder=OUT/'hints'/token
        if not (folder/'receipt.json').exists():
            prepare(row,origin,bridge,folder)
            pin(folder/'receipt.json',dict(protocol=protocol,origin=origin['sha'],png=[digest(folder/k) for k in ('current.png','hull.png')]))
        assert read(folder/'receipt.json')==dict(protocol=protocol,origin=origin['sha'],png=[digest(folder/k) for k in ('current.png','hull.png')])
        return i,(row,token,folder,origin,old['pool']['C'])
    driver.state('prepare')
    with ThreadPoolExecutor(6) as ex:
        data=dict(ex.map(setup,rows))
    assert len({x[1] for x in data.values()})==len(rows)
    def one(i,arm,m):
        row,token,folder,origin,_=data[i]
        dest=OUT/'trials'/i/(arm+str(m)+'.json')
        if not dest.exists():
            imgs=row['images']+[str(folder/'current.png')]
            prompt=COMMON
            if arm=='hull':
                imgs.append(str(folder/'hull.png'))
                prompt+=(' Image 10 shows XY, XZ, YZ projections of two approximate visual hulls made by intersecting the eight silhouette cones. '
                         'Blue is allowed by target only, red by current only, gray by both. Treat the hulls as upper bounds. '
                         'Use the original views to verify each suggested correction. Thin walls and cavities may be hidden.')
            prompt+='\n'+MODES[m]+'\nCurrent code:\n'+origin['code']
            rec=search[arm].call(dict(id=token),'edit'+str(m),imgs,prompt,TEMPS[m])
            code=rec.pop('code')
            valid=measure(bridge,row,code) if code and not rec['truncated'] else None
            pin(dest,dict(protocol=protocol,trial=rec,candidate=valid))
        assert read(dest)['protocol']==protocol
    tasks=[(r['id'],a,m) for r in rows for m in range(2) for a in ARMS]
    try:
        pid=driver.ready()
        driver.state('paired_rewrite',service_pid=pid,requests=len(tasks))
        with ThreadPoolExecutor(24) as ex:
            futures=[ex.submit(one,*t) for t in tasks]
            for n,f in enumerate(as_completed(futures),1):
                f.result()
                publish(OUT/'progress.json',dict(phase='paired_rewrite',n=n,total=len(tasks)))
    finally:
        if driver.owned():
            driver.state('release')
            driver.execute(driver.SCRIPT,'stop',system=True)
    assert not driver.owned()
    frozen={}
    for i,(row,token,folder,origin,original) in data.items():
        pool=dict(C=original,incumbent=origin)
        arms=dict(C='C',incumbent='incumbent')
        trials={}
        for arm in ARMS:
            keys=[arm+str(m) for m in range(2)]
            for k in keys:
                rec=read(OUT/'trials'/i/(k+'.json'))
                assert rec['protocol']==protocol
                trials[k]=rec['trial']
                if rec['candidate']:pool[k]=rec['candidate']
            arms[arm]=winner(pool,'incumbent',keys)
        arms['guarded']=arms['hull']
        arms['combined']=winner(pool,'incumbent',[k for k in trials])
        dest=OUT/'blind'/(i+'.json')
        pin(dest,dict(id=i,protocol=protocol,pool=pool,arms=arms,trials=trials))
        frozen[i]=digest(dest)
    pin(OUT/'sealed.json',dict(protocol=protocol,rows=frozen))


def score():
    import numpy as np
    from no_retrieval_audit import audit
    from iter2_joint import pin,NORM,RAW,FIELDS
    audit(OUT)
    values=read(OUT/'paired.json')
    rows={i:read(OUT/'blind'/(i+'.json')) for i in values}
    pairs={}
    boot=np.random.default_rng(42).integers(60,size=(10000,60))
    for k in FIELDS:
        d=np.array([v[rows[i]['arms']['hull']][k]-float(v[rows[i]['arms']['repeat']][k]) for i,v in values.items()])
        pairs[k]=dict(delta=float(d.mean()),ci95=np.quantile(d[boot].mean(1),[.025,.975]).tolist(),
                      gain=int((d>1e-6).sum()),hurt=int((d< -1e-6).sum()))
    raw={}
    for arm in ARMS:
        keys=[arm+str(m) for m in range(2)]
        res=[v.get(k,{}) for v in values.values() for k in keys]
        t=[r['trials'][k] for r in rows.values() for k in keys]
        raw[arm]=dict(n=len(res),accepted=sum(r['arms'][arm]!='incumbent' for r in rows.values()),
                      tokens=sum(x['completion_tokens'] for x in t),input_tokens=sum(x['prompt_tokens'] for x in t),
                      truncated=sum(x['truncated'] for x in t),**{f:sum(m.get(f,0) for m in res)/len(res) for f in FIELDS})
    pin(OUT/'comparison.json',dict(primary=pairs,direct=raw,passed=pairs[NORM]['delta']>=.005 and pairs[RAW]['delta']>=0,
                                 metrics=digest(OUT/'summary.json')))
    driver.state('complete','completed')


if __name__=='__main__':
    os.umask(0o077)
    assert __debug__
    if sys.argv[1:] in (['base'],['stop']):
        driver.service.RUN=OUT
        driver.service.main()
    elif sys.argv[1:]==['score']:
        score()
    else:
        assert len(sys.argv)==1
        OUT.mkdir(exist_ok=True,parents=True)
        with (OUT/'driver.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:
                if not (OUT/'sealed.json').exists():predict()
                driver.state('score')
                driver.execute(driver.SCRIPT,'score')
            except Exception as exc:
                driver.state('halt','attention_required',error_type=type(exc).__name__)
                raise

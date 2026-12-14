"""Uniform geometry and registered renders for Dev-Evolve candidates. No reference geometry."""
import base64,fcntl,importlib.util,os,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from bench_manifest import read,digest,publish,write,MAN,lines,RUN
from iter2_joint import pin,sha
from iter25_cut_screen import programs
from iter6_render_dev import cp,DEV,OUT as RENDER,STORE,COLOR,registered,align,describe,color
from iter8_material import OUT as LIB

I=RUN/'iteration2'
OUT=I/'common_geometry'
CACHE=STORE.parent/'common_geometry'
cv2.setNumThreads(1)


def state(phase,**extra):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),**extra,
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def sandbox():
    # New private worker. Retain policy checks, limits and original scoring code.
    src=Path('geometry_sandbox')
    dst=OUT/'sandbox'
    marker='            report = describe(shape)\n'
    raw=cp.patch_worker((src/'cad_worker_a6000.py').read_text())
    assert raw.count(marker)==1
    extra="""            if report["valid"] and solid_count==1:
                report["area"] = float(shape.Area())
                report["inertia"] = [[float(v) for v in row] for row in cq.Shape.matrixOfInertia(shape)]
"""
    raw=raw.replace(marker,marker+extra)
    compile(raw,'cad_worker_a6000.py','exec')
    write(dst/'cad_worker_a6000.py',raw.encode(),immutable=True)
    f=dst/'cad_worker_bridge.py'
    write(f,(src/f.name).read_bytes(),immutable=True)
    spec=importlib.util.spec_from_file_location('geometry_bridge',f)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def descriptor(report):
    # Central inertia J = mass*(trace(Cov)*I-Cov). Match iter8_material.shape.
    d=np.sort(np.array(report['dimensions'],float))
    v=report['volume']
    vals=np.linalg.eigvalsh(report['inertia'])
    eig=(vals.sum()*.5-vals[::-1])/v
    assert np.isfinite(eig).all() and d[0]>0 and v>0 and eig.min()>=-1.e-6*d[-1]**2
    return [float(v/d.prod()),float(d[0]/d[-1]),float(d[1]/d[-1]),float(2*v/report['area']/d[0]),
            *(np.sqrt(np.maximum(eig,0)*12)/d[-1]).tolist()]


def smoke(bridge):
    for p in ['','.translate((50,-130,71))','.rotate((0,0,0),(1,0,0),90)']:
        code="import cadquery as cq\nresult = cq.Workplane('XY').box(2,4,8)"+p
        r=bridge.sandbox_run(dict(exec_render=True,code=code,render_views=False,cand_timeout=90),timeout=130)
        assert r['ok'] and r['report']['valid_single']
        g=descriptor(r['report'])
        assert np.allclose(g,[1,.25,.5,4/7,.25,.5,1],atol=1e-6)


def inputs():
    win,source=programs()
    previous=read(RENDER/'report.json')
    assert previous['seal']==digest(RENDER/'sealed.json') and previous['consistent']==60
    render=read(RENDER/'sealed.json')
    assert render['protocol']==digest(RENDER/'protocol.json')
    lock=read(RENDER/'protocol.json')
    assert lock['source']==digest(DEV/'sealed.json') and lock['queries']==digest(MAN/'image_dev.jsonl')
    assert lock['palette']==digest(COLOR/'calibration.json')
    photos={q['id']:q for q in lines(MAN/'image_dev.jsonl')}
    files={r['id']:r['sha'] for r in read(DEV/'sealed.json')}
    assert len(win)==60 and set(photos)==set(files)=={i for i,_,_ in win}
    assert digest(LIB/'retrieved.json')==read(LIB/'report.json')['retrieved']
    assert digest(DEV/'admitted.json')==read(LIB/'protocol.json')['sources'][0]
    peers=read(DEV/'admitted.json')['neighbors']
    work,groups={},{}
    for i,winner,c in win:
        path=DEV/'blind'/(i+'.json')
        assert digest(path)==files[i]
        old=read(path)
        keys=render['groups'][i]['keys'].copy()
        if winner=='rotated':keys[winner]=sha(c)
        assert keys[winner]==sha(c)
        groups[i]=dict(winner=winner,keys=keys)
        for k,h in keys.items():
            code=c if k=='rotated' else old['codes'][k]
            assert h==sha(code)
            if k!='rotated':
                r=render['values'][h]
                assert r['ok'] and r['id']==i and r['file']==digest(STORE/(h+'.npy'))
            if h in work:assert work[h][0]==i
            else:work[h]=(i,code,k=='rotated')
    return work,groups,photos,source,peers


def prepare():
    state('verify')
    work,groups,photos,source,peers=inputs()
    bridge=sandbox()
    smoke(bridge)
    files=['iter33_measure.py','iter25_cut_screen.py','iter6_render_dev.py','iter6_rgb.py','iter8_material.py',
           'center_probe.py','iter2_rank.py','iter2_index.py','iter8_rank.py','iter14_rank.py','iter16_transfer.py']
    pin(OUT/'protocol.json',dict(source=source,render=digest(RENDER/'sealed.json'),library=digest(LIB/'retrieved.json'),
        scripts={k:digest(Path(k)) for k in files},worker=digest(OUT/'sandbox/cad_worker_a6000.py'),
        gate='At least 170 neighbor pairs with seven features and >=95% within .02 on fill and thin, >=95% within .03 on all seven. No incomplete query may switch.'))
    CACHE.mkdir(parents=True,exist_ok=True)
    cal=read(COLOR/'calibration.json')
    def one(h):
        i,code,rotated=work[h]
        file=OUT/'observed'/(h+'.json')
        if not file.exists():
            rec=dict(id=i,sha=h,ok=False)
            try:
                r=bridge.sandbox_run(dict(exec_render=True,code=code,render_views=rotated,
                                 audit_projection=rotated,cand_timeout=90),timeout=135)
            except bridge.OCCTCandidateError:
                r={}
            if r.get('ok') and r['report']['valid_single']:
                g=descriptor(r['report'])
                if rotated:
                    buffers=[base64.b64decode(t,validate=True) for t in r['pngs_b64']]
                    pics=np.stack([cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR) for b in buffers])
                    boxes=np.array(r['report']['boxes'])
                    reg=registered(photos[i]['images'],buffers,boxes)['reg']
                    current=align(pics,boxes,cp.image_boxes(photos[i]['images']))
                    desc=describe(current)[0]
                    desc[1]=describe(color(current,cal))[0][1]
                    dst=CACHE/(h+'.npy')
                    with dst.with_suffix('.tmp').open('wb') as f:np.save(f,desc,allow_pickle=False)
                    dst.with_suffix('.tmp').replace(dst)
                    rec.update(reg=reg,file=digest(dst))
                else:
                    info=read_cached[h]
                    rec.update(reg=info['reg'],file=info['file'])
                rec.update(ok=True,generated_render=rotated,geo=g)
            pin(file,rec)
        rec=read(file)
        assert rec['id']==i and rec['sha']==h
        return h,rec
    read_cached=read(RENDER/'sealed.json')['values']
    state('measure',n=0,total=len(work))
    values={}
    with ThreadPoolExecutor(6) as pool:
        for h,v in pool.map(one,sorted(work)):
            values[h]=v
            if len(values)%16==0:state('measure',n=len(values),total=len(work))
    matches=[]
    ref=read(LIB/'retrieved.json')
    full=0
    for i,row in groups.items():
        full+=int(all(values[h]['ok'] for h in row['keys'].values()))
        for j,q in enumerate(peers[i]):
            h=row['keys'].get('neighbor'+str(j))
            if h and values[h]['ok'] and ref[q['id']] is not None:
                matches.append(np.abs(np.array(values[h]['geo'])-ref[q['id']]))
    diff=np.stack(matches)
    basic=float((diff[:,:2].max(1)<=.02).mean())
    all7=float((diff.max(1)<=.03).mean())
    passed=len(diff)>=170 and min(basic,all7)>=.95
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),values=values,groups=groups))
    pin(OUT/'report.json',dict(status='completed',n=len(groups),programs=len(work),usable=sum(v['ok'] for v in values.values()),
        complete_groups=full,checked=len(diff),within02=basic,within03_all=all7,passed=passed,
        medians=np.median(diff,axis=0).tolist(),p95=np.quantile(diff,.95,axis=0).tolist(),
        seal=digest(OUT/'sealed.json'),protocol=digest(OUT/'protocol.json')))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                prepare()
                state('completed')
            except Exception:
                state('attention_required')
                raise

"""Dev-only explanation of sealed scores. This process cannot change the prediction seals."""
import base64
from concurrent.futures import ThreadPoolExecutor,as_completed
import fcntl
import importlib.util
import os
from pathlib import Path
import numpy as np
from bench_manifest import RUN, MAN, read, lines, publish, write, digest
from iter2_joint import NORM, SCALE, pin, sha

SRC=RUN/'no_retrieval/dev_fork_v1'
OUT=RUN/'no_retrieval/dev_voxel_v1'
BOX=Path('independent_geometry/sandbox').resolve()


def install():
    src=BOX/'cad_worker_a6000.py'
    dst=OUT/'sandbox'
    bridge=dst/'cad_worker_bridge.py'
    write(bridge,(BOX/bridge.name).read_bytes(),immutable=True)
    code=src.read_text()
    pos='meta = dict(occt_volume=float(shape.Volume()),'
    assert code.count(pos)==1
    code=code.replace(pos,'''\n        dims=describe(shape)['dimensions']
        from collections import Counter
        faces=shape.Faces()
        meta = dict(dims=dims,fill=float(shape.Volume()/np.prod(dims)),faces=dict(Counter(f.geomType() for f in faces)),
                    inner_wires=sum(max(0,len(f.Wires())-1) for f in faces),shells=len(shape.Shells()),
                    occt_volume=float(shape.Volume()),''')
    pos='    result={}\n    for res in [160, 256]:'
    assert code.count(pos)==1
    code=code.replace(pos,'''    def envelope(x):
        return place(x,max(x[2]['dims']),np.asarray(x[2]['bbox_center']),ident,zero)
    poses['envelope']=(envelope(p),envelope(t))
    result={}
    for res in [160, 256]:''')
    compile(code,src.name,'exec')
    write(dst/src.name,code.encode(),immutable=True)
    spec=importlib.util.spec_from_file_location('voxel_bridge',bridge)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run():
    meta=read(SRC/'summary.json')
    assert meta['n']==60 and meta['retrieval'] is False and meta['status']=='complete'
    assert digest(SRC/'sealed.json')==meta['seal'] and digest(SRC/'paired.json')==meta['results_sha256']
    rows=read(SRC/'sealed.json')['rows']
    paired=read(SRC/'paired.json')
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    assert set(rows)==set(paired)==set(refs) and len(rows)==60
    bridge=install()
    pin(OUT/'protocol.json',dict(n=60,method='voxel cross-check only; max(scale,axis0..3) excludes raw, translated and envelope',
        script=digest(Path(__file__)),sandbox=digest(OUT/'sandbox/cad_worker_a6000.py'),
        original=meta['seal'],scores=meta['results_sha256'],choice='guarded',focus='reg >= .94 and Norm < .36'))
    def one(i):
        path=SRC/'blind'/(i+'.json')
        assert digest(path)==rows[i]
        q=read(path)
        k=q['arms']['guarded']
        program=q['pool'][k]
        assert program['sha']==sha(program['code'])
        r=refs[i]
        f=Path(r['step_path'])
        assert f.resolve()==Path('/data/lzh/rsi/readonly_eval/splits/dev_steps')/(i+'.step') and digest(f)==r['step_sha256']
        out=OUT/'cases'/(i+'.json')
        if not out.is_file():
            raw=bridge.sandbox_run(dict(code=program['code'],truth_b64=base64.b64encode(f.read_bytes()).decode()),timeout=600)
            assert raw['valid_single'] and 'voxel' in raw
            pin(out,dict(program=program['sha'],ref=r['step_sha256'],vox=raw['voxel']))
        x=read(out)
        assert x['program']==program['sha'] and x['ref']==r['step_sha256']
        pred,gt=[x['vox'][t+'_mesh'] for t in ['pred','truth']]
        p=paired[i][k]
        m=dict(id=i[:8],arm=k,reg=program['reg'],norm=p[NORM],scale=p[SCALE],
               fill=[pred['fill'],gt['fill']],wires=[pred['inner_wires'],gt['inner_wires']],
               cylinder=[z['faces'].get('CYLINDER',0) for z in (pred,gt)],
               open_edges=sum(z['open_or_nonmanifold_edges'] for z in (pred,gt)))
        vol=[z['occt_volume']/z['inertia_scale']**3 for z in (pred,gt)]
        m['norm_volume_upper']=min(vol)/max(vol)
        for n in ['160','256']:
            v=x['vox']['by_resolution'][n]['poses']
            m['norm_'+n]=max(v[j]['iou'] for j in ('scale','axis0','axis1','axis2','axis3'))
            m['bbox_'+n]=v['envelope']['iou']
        m['scale_256']=v['scale']['iou']
        m['voxel_vol_err']=max(abs(v['scale'][key+'_rel_volume_error']) for key in ('pred','truth'))
        return m
    cases=[]
    with ThreadPoolExecutor(5) as pool:
        for fut in as_completed([pool.submit(one,i) for i in rows]):
            cases.append(fut.result())
            publish(OUT/'progress.json',dict(phase='audit',n=len(cases),pid=os.getpid()))
    cases.sort(key=lambda r:r['id'])
    pin(OUT/'cases.json',cases)
    focus=[c for c in cases if c['reg']>=.94 and c['norm']<.36]
    pin(OUT/'summary.json',dict(n=len(cases),focus=focus,
        open_mesh=sum(c['open_edges']>0 for c in cases),
        bad_volume=sum(c['voxel_vol_err']>.05 for c in cases),
        absdiff_over_05=sum(abs(c['norm']-c['norm_256'])>.05 for c in cases),
        resolution_unstable=sum(abs(c['norm_160']-c['norm_256'])>.03 for c in cases),
        mean_absolute_difference=float(np.mean([abs(c['norm_256']-c['norm']) for c in cases])),
        low_both=sum(c['norm']<.5 and c['norm_256']<.5 for c in cases),
        low_original=sum(c['norm']<.5 for c in cases),seal=meta['seal'],
        pairs=digest(OUT/'cases.json'),protocol=digest(OUT/'protocol.json')))
    publish(OUT/'progress.json',dict(phase='complete',n=60))


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'audit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()

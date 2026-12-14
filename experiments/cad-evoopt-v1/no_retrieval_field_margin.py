"""Dev-only measurement of occupancy vs CAD. Requires sealed choices before reading any STEP."""
import os,base64,importlib.util
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from bench_manifest import RUN,MAN,read,lines,digest,publish,write
from iter2_joint import pin,sha,NORM
from no_retrieval_data64 import occupancy,image,STEP,SCREEN
from no_retrieval_fit64 import predict
from no_retrieval_union import SOURCES,OUT as SOURCE
from no_retrieval_mass import overlap

OUT=RUN/'no_retrieval/dev_field_margin_v1'


def install():
    box=Path('geometry_sandbox')
    dst=OUT/'sandbox'
    f=dst/'cad_worker_bridge.py'
    write(f,(box/f.name).read_bytes(),immutable=True)
    src=(box/'cad_worker_a6000.py').read_text()
    marker='        report = describe(shape)\n        report["solid_count"] = solid_count'
    assert src.count(marker)==1
    extra="""
        if solid_count==1 and report['valid']:
            import numpy as np
            pts,faces=shape.tessellate(max(1e-6,max(report['dimensions'])*.0005),.12)
            if 0<len(faces)<120000:
                tri=np.asarray([p.toTuple() for p in pts],dtype='<f4')[np.asarray(faces,dtype=int)]
                report['tri']=base64.b64encode(tri.tobytes()).decode()
                report['shells']=len(shape.Shells())
"""
    src=src.replace(marker,marker+extra)
    cand='            report = describe(shape)\n            report["solid_count"] = solid_count'
    assert src.count(cand)==1
    src=src.replace(cand,cand+'\n'+'\n'.join('    '+line for line in extra.splitlines()))
    compile(src,'probe','exec')
    write(dst/'cad_worker_a6000.py',src.encode(),immutable=True)
    spec=importlib.util.spec_from_file_location('probe_grid64',f)
    bridge=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    return bridge


def field(m,bounds):
    if 'tri' not in m:return
    v=np.frombuffer(base64.b64decode(m['tri']),'<f4').reshape(-1,3,3).astype(float)
    v-=(v.max((0,1))+v.min((0,1)))/2
    xy=np.einsum('vi,aki->avk',v.reshape(-1,3),SCREEN,optimize=False)
    edges=np.stack([xy.min(1),xy.max(1)],1)
    scale=(bounds*edges).sum()/np.square(edges).sum()
    err=float(abs(bounds-scale*edges).max())
    if abs(v).max()*scale>32*STEP:return
    vol=m['volume']*(scale/STEP)**3
    for sub in (2,4,8):
        x,odd=occupancy(v*scale,sub)
        if odd/(64*sub)**2<.004 and abs(x.sum()/vol-1)<.045:
            return np.clip(x,0.,1.),err,float(vol)


def main():
    meta=read(SOURCE/'summary.json')
    assert meta['n']==60 and meta['seal']==digest(SOURCE/'sealed.json')
    sel=read(SOURCE/'sealed.json')
    rows=lines(MAN/'image_dev.jsonl')
    assert len(rows)==60 and {q['id'] for q in rows}==set(sel['rows'])
    objs={}
    for tag,p in SOURCES.items():
        assert digest(p/'sealed.json')==sel['parents'][tag] and digest(p/'paired.json')==meta['scores'][tag]
        objs[tag]=read(p/'sealed.json')['rows'],read(p/'paired.json')
    hints,w=predict(rows)
    sandbox=install()
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={x['id']:x for x in lines(MAN/'bench_refs.jsonl') if x['split']=='dev'}
    assert set(refs)==set(sel['rows'])
    pin(OUT/'protocol.json',dict(parent=meta['seal'],worker=digest(OUT/'sandbox/cad_worker_a6000.py'),
           weights=w,source=digest(Path(__file__)),n=60,rule='Diagnose program fit and field in identical camera frame. No change to predictions. Not OCCT scoring.'))
    def one(j):
        row=rows[j];i=row['id']
        tag,k=sel['rows'][i]['union']
        path=SOURCES[tag]/'blind'/(i+'.json')
        assert digest(path)==objs[tag][0][i]
        m=read(path)['pool'][k]
        assert m['sha']==sha(m['code'])
        norm=objs[tag][1][i][k][NORM]
        ref=refs[i];step=Path(ref['step_path'])
        assert step.resolve()==Path('/data/lzh/rsi/readonly_eval/splits/dev_steps')/(i+'.step') and digest(step)==ref['step_sha256']
        rec=dict(id=i[:8],norm=norm,choice=k,tag=tag)
        path=OUT/'observations'/(i+'.json')
        if path.exists():return read(path)
        truth=sandbox.sandbox_run(dict(step_b64=base64.b64encode(step.read_bytes()).decode()),timeout=150)
        pred=sandbox.sandbox_run(dict(exec_render=True,render_views=False,code=m['code'],cand_timeout=90),timeout=145)['report']
        assert truth['valid_single'] and pred['valid_single']
        bounds=image(row)[1]
        a,b=field(truth,bounds),field(pred,bounds)
        rec.update(shells=truth.get('shells'),valid_measurement=a is not None and b is not None)
        if rec['valid_measurement']:
            v,err,vol=a
            p,perr,pvol=b
            h=hints[j]
            rec.update(err=err,pred_err=perr,truth_vs_field=overlap(v,h),truth_vs_cad=overlap(v,p),
                field_vs_cad=overlap(h,p),cad_volume_ratio=pvol/vol,field_volume_ratio=float(h.sum()/vol),
                thin_voxels=float(min(truth['dimensions'])*((vol/truth['volume'])**(1/3))))
        pin(path,rec)
        return rec
    with ThreadPoolExecutor(8) as pool:results=list(pool.map(one,range(60)))
    pin(OUT/'details.json',results)
    sets={}
    good=[x for x in results if x['valid_measurement'] and x['err']<=4]
    for tag,part in [('all',good),('low',[x for x in good if x['norm']<.50]),('higher',[x for x in good if x['norm']>=.5])]:
        sets[tag]=dict(n=len(part),too_dense=sum(r['cad_volume_ratio']>1.5 for r in part),
             network_dense=sum(r['field_volume_ratio']>1.5 for r in part),
             visible_gap=sum(r['truth_vs_field']>r['truth_vs_cad']+.10 for r in part),
             cavities=sum(r['shells']>1 for r in part),
             **{k:float(np.mean([r[k] for r in part])) for k in ['truth_vs_field','truth_vs_cad','field_vs_cad','norm']})
    pin(OUT/'summary.json',dict(n=60,measurement=sets,details=digest(OUT/'details.json'),protocol=digest(OUT/'protocol.json')))
    print(sets)


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    main()

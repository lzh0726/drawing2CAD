"""Dev60: keep each locked pose and shape; preserve only the source box datum."""
import os,time,fcntl,base64
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from bench_manifest import read,lines,MAN,digest,publish,RUN
from iter11_pose import rotation,transform
from iter11_occt import OUT as POSE,I,sha,pin,training_code,summary,FIELDS,NORM

OUT=I/'axis_datum_dev'


def state(phase,**extra):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**extra))


def offset(k,dim,center):
    # A box based on [0,L] stays based on [0,L'] after rotation; centered axes stay centered.
    # Do not infer a new origin on ambiguous axes. Keep their previous box center.
    r=rotation(k)
    extent=np.abs(r)@dim
    fraction=center/dim
    datum=np.rint(2*fraction)*.5
    anchored=(np.abs(datum)<=.5)&(np.abs(datum-fraction)<1.e-5)
    desired=np.where(anchored,extent*datum,center)
    return desired-r@center,anchored


def check():
    a=np.array([12.,20.,8.])
    assert np.allclose(offset(4,a,np.array([0.,0.,4.]))[0],[0,0,8])
    assert np.allclose(offset(1,a,np.array([6.,10.,4.]))[0],[20,0,0])
    assert np.allclose(offset(1,a,np.zeros(3))[0],0)
    assert not offset(3,a,np.array([2.,3.,1.]))[1].any()


def frame(bridge,program):
    result=bridge.sandbox_run(dict(exec_render=True,code=program,render_views=False,cand_timeout=90),timeout=130)
    assert result['ok'] and result['report']['valid_single']
    q=result['report']
    dims=np.array(q['dimensions'])
    assert np.isfinite(dims).all() and min(dims)>0
    return dims,np.array(q['center']),q['volume']


def prepare():
    from score_stage import p1
    check()
    prior=read(POSE/'report.json')
    assert prior['seal']==digest(POSE/'sealed.json') and not prior['timeouts']
    lock=read(POSE/'sealed.json')
    assert digest(POSE/'admitted.json')==lock['admission']
    assert all(digest(Path(k))==v for k,v in read(POSE/'protocol.json')['scripts'].items())
    candidates=read(POSE/'admitted.json')['neighbors']
    pin(OUT/'protocol.json',dict(parent=digest(POSE/'report.json'),script=digest(Path(__file__)),
        policy='Keep pose and program. Preserve centered or min/max anchored axes by relative extent, otherwise preserve unrotated box center.',
        gate='Norm gain >=.01 vs previous bank, paired lower95>0; Raw and Scale do not decline vs bank; Raw above world rotation. Validity unchanged and no timeouts. No target coordinates.',
        resamples=10000,seed=42))
    def one(row):
        i=row['id']
        f=POSE/'blind'/(i+'.json')
        assert digest(f)==row['hash']
        r=read(f)
        slot=r['selected']
        if slot=='prior':return dict(id=i,changed=False)
        a=r['candidates'][slot]
        code=training_code(candidates[i][int(slot[5:])])
        k=a['turn']
        assert a['program']==transform(code,k) and sha(code)==a['source_sha']
        dims,center,v=frame(p1.bridge,code)
        delta,anchored=offset(k,dims,center)
        info=dict(id=i,pose=k,source=a['sha'],active=int(anchored.sum()))
        if np.linalg.norm(delta)<1.e-6*dims.max():return dict(info,changed=False)
        new=a['program']+'\nresult = result.translate('+repr(tuple(delta.tolist()))+')'
        lengths,bbox,vol=frame(p1.bridge,new)
        assert np.allclose(lengths,abs(rotation(k))@dims,rtol=1.e-5,atol=1.e-5)
        assert np.allclose(bbox,rotation(k)@center+delta,atol=1.e-5*dims.max())
        assert np.isclose(v,vol,rtol=1.e-6)
        return dict(info,changed=True,code=new,sha=sha(new))
    with ThreadPoolExecutor(max_workers=5) as pool:
        results=list(pool.map(one,lock['rows']))
    assert len(results)==60 and sum('pose' in r for r in results)==prior['switches']
    pin(OUT/'sealed.json',dict(rows=results,protocol=digest(OUT/'protocol.json')))


def assess():
    from score_stage import p1
    report=read(POSE/'report.json')
    lock=read(OUT/'sealed.json')
    assert digest(OUT/'protocol.json')==lock['protocol']
    assert read(OUT/'protocol.json')['parent']==digest(POSE/'report.json')
    assert digest(POSE/'paired.json')==report['pairs']
    old=read(POSE/'paired.json')
    fp=''.join(digest(p1.LEGACY/k) for k in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==report['scoring']
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    assert len(old)==len(refs)==60 and set(old)==set(refs)=={r['id'] for r in lock['rows']}
    def one(q):
        i=q['id']
        if not q['changed']:return i,old[i]['new']
        code=q['code']
        assert sha(code)==q['sha']
        ref=refs[i]
        step=Path(ref['step_path'])
        assert digest(step)==ref['step_sha256']
        dest=OUT/'scores'/(sha(ref['step_sha256']+fp+code)+'.json')
        if not dest.exists():
            result=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',base64.b64encode(step.read_bytes()).decode())
            assert 0<=result[NORM]<=1.000001
            pin(dest,dict(**{k:result[k] for k in FIELDS},timeout=result.get('status')=='scoring_timeout'))
        return i,read(dest)
    with ThreadPoolExecutor(max_workers=5) as pool:updated=dict(pool.map(one,lock['rows']))
    pin(OUT/'paired.json',updated)
    compare={}
    for key in ('old','new'):
        compare[key]={}
        for f in FIELDS:
            a,b=[np.array([old[i][key][f] if before else updated[i][f] for i in sorted(old)],float) for before in (True,False)]
            assert abs(a.mean()-report['metrics'][f][key])<1.e-9
            compare[key][f]=summary(a,b)
    z=compare['old']
    timeout=sum(bool(m.get('timeout')) for m in updated.values())
    passed=z[NORM]['delta']>=.01 and z[NORM]['ci95'][0]>0 and compare['new']['iou_raw']['delta']>0 and not timeout
    passed=passed and all(z[f]['delta']>=0 for f in ('iou_scale_aligned','iou_raw','valid_single'))
    pin(OUT/'report.json',dict(n=60,metrics=z,vs_world=compare['new'],timeout=timeout,
       moved=sum(v['changed'] for v in lock['rows']),selected=report['switches'],
       anchored_axes=sum(q.get('active',0) for q in lock['rows']),seal=digest(OUT/'sealed.json'),
       protocol=lock['protocol'],pairs=digest(OUT/'paired.json'),scoring=fp,passed=passed))


if __name__=='__main__':
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('frame')
                if not (OUT/'sealed.json').exists():prepare()
                state('occt')
                assess()
                state('completed')
            except Exception:
                state('attention_required')
                raise

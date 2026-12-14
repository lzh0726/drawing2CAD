"""Validate one fixed pose+datum rule. Separate admission, lock and OCCT evaluation."""
import base64,os,fcntl,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from bench_manifest import RUN,MAN,SIM,read,digest,lines,publish
from iter11_pose import prepare,ix,rotation,transform,OUT as SCREEN,D
from iter11_occt import I,BASE,sha,pin,training_code,admit,summary,choose,cp,visual,FIELDS,NORM,OUT as POSE
from iter11_datum import frame,offset,OUT as DEV

OUT=I/'axis_datum_val'
V=D.parent/'val'


def state(phase,**extra):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**extra))


def initialize():
    report=read(DEV/'report.json')
    assert report['passed'] and report['seal']==digest(DEV/'sealed.json') and report['protocol']==digest(DEV/'protocol.json')
    assert digest(Path('iter11_datum.py'))==read(DEV/'protocol.json')['script']
    assert read(DEV/'protocol.json')['parent']==digest(POSE/'report.json')
    assert all(digest(Path(k))==v for k,v in read(POSE/'protocol.json')['scripts'].items())
    assert digest(SCREEN/'report.json')==read(POSE/'protocol.json')['screen']
    assert digest(SCREEN/'shortlist.json')==read(SCREEN/'report.json')['seal']
    assert digest(MAN/'bench.jsonl')==read(RUN/'manifest_audit.json')['blind_manifest']
    assert digest(ix.ROOT/'index.json')==read(SCREEN/'protocol.json')['gallery']
    assert digest(ix.PARENT)==read(SCREEN/'protocol.json')['source']==read(SIM/'split_audit.json')['pool_candidates_sha256']
    assert digest(V/'sealed.json')==read(V/'report.json')['seal']
    assert digest(D/'sealed.json')==read(D/'report.json')['seal']
    pin(OUT/'protocol.json',dict(development=digest(DEV/'report.json'),baseline=digest(V/'report.json'),
        val=digest(V/'sealed.json'),images=digest(MAN/'image_val.jsonl'),gallery=digest(ix.ROOT/'index.json'),
        source=digest(ix.PARENT),split='same 60 validation IDs, fixed rule vs prior bank, all 60 in denominator',
        scripts={f:digest(Path(f)) for f in ['iter13_val.py','iter11_pose.py','iter11_occt.py','iter11_datum.py',
             'iter2_library.py','iter2_bank.py','iter2_index.py','iter9_selective.py']},
        rule='24 proper rotations + three screened library programs; original guard +.010 and -.015; preserve unrotated candidate datum.',
        gate='gain >=.01, paired lower95>0, nondecreasing raw, scale and validity, no timeout',seed=42,bootstrap=10000))
    bench=lines(MAN/'bench.jsonl')
    dev=lines(MAN/'image_dev.jsonl')
    val=lines(MAN/'image_val.jsonl')
    assert len(dev)==len(val)==60 and len({m['id'] for m in dev+val})==120
    assert all(m in bench for m in dev+val) and not {m['id'] for m in dev+val}.intersection(x['id'] for x in lines(ix.PARENT))
    return dev,val


def retrieve(rows,tag):
    # Project each query in the 24 reference frames. One pose per distinct library rendering.
    x,omit=prepare(rows)
    norm=(x*x).sum(2)
    planes=[np.ascontiguousarray(x[:,j]) for j in range(3)]
    pools=[[] for _ in x]
    n=0
    cnt=0
    for part in read(ix.ROOT/'index.json'):
        path=ix.path(part['shard'])
        assert digest(path)==part['sha']
        with np.load(path,allow_pickle=False) as f:
            y=f['desc'].astype(np.float32)
            ids,keys=f['ids'],f['keys']
        s=np.zeros((len(x),len(ids)),np.float32)
        for j,w in enumerate((.55,.30,.15)):
            b=np.ascontiguousarray(y[:,j])
            dot=planes[j]@b.T
            s+=w*dot/(norm[:,j,None]+np.square(b).sum(1)-dot+1.e-6)
        off=np.isin(keys,list(omit))
        cnt+=int(off.sum())
        s[:,off]=-1
        for i,idx in enumerate(np.argpartition(-s,7,axis=1)[:,:8]):
            pools[i].extend((float(s[i,j]),str(ids[j]),str(keys[j])) for j in idx if s[i,j]>=0)
            pools[i]=sorted(pools[i],key=lambda r:(-r[0],r[1]))[:8]
        n+=len(y)
        state(tag,n=n)
    assert n==80698
    results={}
    for i,r in enumerate(rows):
        options=sorted(((v,k,s,h) for k in range(24) for v,s,h in pools[k*len(rows)+i]),key=lambda a:(-a[0],a[1],a[2]))
        keep={}
        for v,k,s,h in options:
            if h not in keep:keep[h]=dict(sim=v,turn=k,id=s,key=h)
            if len(keep)==8:break
        assert len(keep)==8 and len({x['id'] for x in keep.values()})==8 and not set(keep).intersection(omit)
        results[r['id']]=dict(options=list(keep.values()),exact_excluded=0,identity=pools[i][0][0])
    return results,cnt


def trial(bridge,img,folder,expected,eligible):
    sid=img['id']
    path=folder/'blind'/(sid+'.json')
    assert digest(path)==expected[sid]
    original=read(path)
    before=original['three']
    assert original['visual'][before]['ok']
    known={v['sha'] for v in original['visual'].values()}
    choices={}
    programs={}
    for j,entry in enumerate(eligible):
        code=training_code(entry)
        k=entry['turn']
        if k==0 and sha(code) in known:continue
        rotated=transform(code,k) if k else code
        key='extra'+str(j)
        choices[key]=visual(bridge,img,rotated)
        programs[key]=(k,code,rotated)
    pick=choose(original['visual'][before],choices)
    answer=dict(id=sid,before=before,choice=pick,extra=len(choices),usable=sum(v['ok'] for v in choices.values()))
    if pick=='prior':return answer
    k,src,code=programs[pick]
    dims,center,v=frame(bridge,src)
    delta,_=offset(k,dims,center)
    if np.linalg.norm(delta)>=1.e-6*dims.max():
        code+='\nresult = result.translate('+repr(tuple(delta.tolist()))+')'
    length,bbox,vol=frame(bridge,code)
    assert np.allclose(length,abs(rotation(k))@dims,rtol=1.e-5,atol=1.e-5)
    assert np.allclose(bbox,rotation(k)@center+delta,atol=1.e-5*dims.max()) and np.isclose(v,vol,rtol=1.e-6)
    return dict(answer,code=code,sha=sha(code),source=sha(src),turn=k)


def select(dev,val):
    if not (OUT/'replay.json').exists():
        replay,count=retrieve(dev,'replay')
        assert count==read(SCREEN/'report.json')['excluded']
        prior=read(SCREEN/'shortlist.json')
        for i,r in replay.items():
            assert [(p['id'],p['key'],p['turn']) for p in r['options']]==[(p['id'],p['key'],p['turn']) for p in prior[i]['options']]
        assert set(replay)==set(prior)
        pin(OUT/'replay.json',dict(n=len(dev),options=480,passed=True,protocol=digest(OUT/'protocol.json')))
    assert read(OUT/'replay.json')['protocol']==digest(OUT/'protocol.json')
    if not (OUT/'shortlist.json').exists():
        options,count=retrieve(val,'retrieve')
        pin(OUT/'exclusions.json',dict(excluded_union=count))
        pin(OUT/'shortlist.json',options)
    state('admit')
    if not (OUT/'admitted.json').exists():admit(val,OUT)
    near=read(OUT/'admitted.json')['neighbors']
    expected={r['id']:r['sha'] for r in read(V/'sealed.json')}
    assert set(near)==set(expected)=={v['id'] for v in val} and all(len(p)<=3 for p in near.values())
    bridge=cp.sandbox()
    state('render')
    source=digest(OUT/'admitted.json')
    def one(img):
        i=img['id']
        path=OUT/'blind'/(i+'.json')
        if not path.exists():
            pin(path,dict(trial(bridge,img,V,expected,near[i]),admission=source))
        r=read(path)
        assert r['id']==i and r['admission']==source
        return dict(id=i,sha=digest(path))
    with ThreadPoolExecutor(max_workers=6) as pool:
        pin(OUT/'sealed.json',dict(rows=list(pool.map(one,val)),protocol=digest(OUT/'protocol.json'),admission=source))


def assess():
    from score_stage import p1
    seal=read(OUT/'sealed.json')
    assert seal['protocol']==digest(OUT/'protocol.json') and seal['admission']==digest(OUT/'admitted.json')
    proto=read(OUT/'protocol.json')
    assert proto['baseline']==digest(V/'report.json') and proto['val']==digest(V/'sealed.json')
    assert all(digest(Path(k))==v for k,v in proto['scripts'].items())
    fp=''.join(digest(p1.LEGACY/k) for k in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==read(DEV/'report.json')['scoring']==read(BASE/'metrics/C.json')['scoring_implementation']
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='val'}
    old={r['id']:r for r in read(V/'paired.json')}
    assert digest(V/'paired.json')==read(I/'rank_disagreement_val/report.json')['baseline']
    assert len(old)==len(refs)==60 and set(refs)==set(old)=={q['id'] for q in seal['rows']}
    def one(x):
        i=x['id']
        path=OUT/'blind'/(i+'.json')
        assert digest(path)==x['sha']
        r=read(path)
        assert r['before']==old[i]['arm']
        before=old[i]['metrics'][r['before']]
        if r['choice']=='prior':return i,dict(old=before,new=before,switch=False)
        assert sha(r['code'])==r['sha']
        step=Path(refs[i]['step_path'])
        assert digest(step)==refs[i]['step_sha256']
        dest=OUT/'scores'/(sha(refs[i]['step_sha256']+fp+r['code'])+'.json')
        if not dest.exists():
            m=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+r['code']+'\n```',base64.b64encode(step.read_bytes()).decode())
            assert 0<=m[NORM]<=1.000001
            pin(dest,dict(**{k:m[k] for k in FIELDS},timeout=m.get('status')=='scoring_timeout'))
        return i,dict(old=before,new=read(dest),switch=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        rows=dict(pool.map(one,seal['rows']))
    stats={k:summary(*[np.array([rows[i][j][k] for i in sorted(rows)],float) for j in ['old','new']]) for k in FIELDS}
    previous=read(V/'report.json')['methods']['three']
    assert not previous['timeouts'] and all(abs(stats[k]['old']-previous['mean'][k])<1.e-9 for k in FIELDS)
    timeouts=sum(bool(v['new'].get('timeout')) for v in rows.values())
    passed=stats[NORM]['delta']>=.01 and stats[NORM]['ci95'][0]>0 and not timeouts
    passed=passed and all(stats[k]['delta']>=0 for k in ('iou_raw','iou_scale_aligned','valid_single'))
    pin(OUT/'paired.json',rows)
    pin(OUT/'report.json',dict(n=60,metrics=stats,passed=passed,switched=sum(r['switch'] for r in rows.values()),
        timeouts=timeouts,scoring=fp,seal=digest(OUT/'sealed.json'),protocol=seal['protocol'],pairs=digest(OUT/'paired.json')))


if __name__=='__main__':
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('prepare')
                a,b=initialize()
                if not (OUT/'sealed.json').is_file():select(a,b)
                state('occt')
                assess()
                state('completed')
            except Exception:
                state('attention_required')
                raise

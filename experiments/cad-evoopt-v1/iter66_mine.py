"""Dev-Mine transfer only. Preserve the pose, registration, weights and query split."""
import os,time,fcntl,base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from bench_manifest import RUN,SIM,read,lines,digest,publish
from iter2_joint import sha,pin,FIELDS,BASE,NORM,RAW,SCALE
from iter2_bank import cp,visual
from iter2_library import ix
from iter5_voxel import meshes
from iter9_selective import summary
from iter60_trial import construct
import iter66_voted as vote

D=RUN/'iteration2'
OLD=D/'pose_pool_mine'
MINE=D/'pose_agreement_mine'
OUT=D/'cut_mine'
NAMES=('current','base')
SOURCE='80895835b1294d800b9acb53713ae8ed5ee4bb93fdab7c32966266fe69959d32'


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,at=time.time(),pid=os.getpid(),
            start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def inputs():
    assert digest(OLD/'report.json')==SOURCE
    report=read(OLD/'report.json')
    assert report['seal']==digest(OLD/'sealed.json') and report['protocol']==digest(OLD/'protocol.json')
    assert digest(MINE/'report.json')==read(OLD/'protocol.json')['earlier']
    assert read(MINE/'report.json')['seal']==digest(MINE/'sealed.json')
    assert digest(ix.ROOT/'index.json')==read(OLD/'protocol.json')['index']
    audit=read(SIM/'split_audit.json')
    assert audit['status']=='passed' and not any(audit['intersections'].values())
    assert audit['pool_candidates_sha256']==digest(ix.PARENT)
    assert digest(SIM/'phase1_cases.jsonl')==audit['phase1_cases_sha256']
    photos={r['id']:dict(id=r['id'],images=r['images']) for r in lines(SIM/'phase1_cases.jsonl') if r['split']=='dev_mine'}
    assert len(photos)==200 and set(photos).isdisjoint(a['id'] for a in lines(ix.PARENT))
    assert all(Path(v).resolve().is_relative_to(Path('/data/lzh')) and 'holdout' not in Path(v).resolve().parts
               for m in photos.values() for v in m['images'])
    src=read(OLD/'sealed.json')['rows']
    mine={r['id']:r['sha'] for r in read(MINE/'sealed.json')['rows']}
    assert src.keys()==mine.keys()==photos.keys()
    inputs={}
    for i,h in sorted(mine.items()):
        assert len(i)==36 and Path(i).name==i
        orig=MINE/'blind'/(i+'.json')
        pool=OLD/'blind'/(i+'.json')
        assert digest(orig)==h and digest(pool)==src[i]['file']
        data=read(pool)
        keys=dict(current=data['current'],base='f'+str(read(orig)['plans']['base']))
        assert src[i]['plans']['current']==keys['current']
        unique=sorted(set(keys.values()))
        cand={k:data['candidates'][k] for k in unique}
        assert all(sha(a['code'])==a['sha'] for a in cand.values())
        inputs[i]=(keys,cand)
    return photos,inputs


def library(inputs):
    chosen={v['source']:v['key'] for _,c in inputs.values() for v in c.values()}
    masks={}
    for part in read(ix.ROOT/'index.json'):
        f=ix.path(part['shard'])
        assert digest(f)==part['sha']
        with np.load(f,allow_pickle=False) as cache:
            ids=cache['ids'].tolist()
            rows=[j for j,k in enumerate(ids) if k in chosen]
            if not rows:continue
            keys=cache['keys']
            desc=cache['desc']
            for j in rows:
                assert keys[j]==chosen[ids[j]]
                masks[ids[j]]=desc[j,0].copy()
    assert masks.keys()==chosen.keys()
    state('library',len(chosen))
    items=[dict(id=i) for i in sorted(chosen)]
    raw={items[j]['id']:b for j,b in meshes(items,range(len(items)))}
    assert raw.keys()==chosen.keys()
    return masks,raw


def prepare(photos,inputs,models):
    state('index')
    masks,raw=library(inputs)
    cp.OUT=OUT
    bridge=cp.sandbox()
    for k in ('cad_worker_a6000.py','cad_worker_bridge.py'):
        assert digest(OUT/'sandbox'/k)==digest(D/'peer_physical/sandbox'/k)
    protocol=digest(OUT/'protocol.json')
    def attempt(i,v,p,q):
        key=v['source']
        out=dict(status='no_grid',code=v['code'],applied=0,attempted=0,visual_ok=False)
        obs=vote.registered(v,raw[key],masks[key])
        if obs is None:return out
        grid,geom=obs
        ops=vote.select(grid,p,q)
        if not ops:return dict(out,status='no_change')
        r=construct(bridge,dict(label='cut',peers=[key],cuts=ops),lambda j:(v['code'],geom),{key:grid})
        out.update(code=r['cut'],status=r['status'],attempted=len(ops),applied=r['applied'])
        if not r['applied']:return out
        assert sha(out['code'])!=v['sha']
        pre,post=[visual(bridge,photos[i],text) for text in (v['code'],out['code'])]
        if pre['ok'] and post['ok']:
            out['delta_reg']=post['reg']-pre['reg']
            out['delta_value']=post['value']-pre['value']
            out['visual_ok']=bool(out['delta_value']>.003 and out['delta_reg']>=-.015)
        return out
    predicted={}
    ids=sorted(inputs)
    for start in range(0,len(ids),12):
        subset=ids[start:start+12]
        x=np.stack([ix.query(photos[j])[0] for j in subset])
        p,q=vote.predict(models,x)
        predicted.update({j:(a,b) for j,a,b in zip(subset,p,q,strict=True)})
    def work(i):
        keys,c=inputs[i]
        path=OUT/'blind'/(i+'.json')
        if not path.exists():
            answers={k:attempt(i,v,*predicted[i]) for k,v in c.items()}
            pin(path,dict(id=i,keys=keys,answers=answers,protocol=protocol))
        row=read(path)
        assert row['id']==i and row['protocol']==protocol and row['keys']==keys
        assert row['answers'].keys()==c.keys()
        return i,digest(path)
    files={}
    with ThreadPoolExecutor(4) as pool:
        for i,h in pool.map(work,ids):
            files[i]=h
            state('build',len(files))
    pin(OUT/'sealed.json',dict(protocol=protocol,files=files))


def assess(inputs):
    from score_stage import p1
    files=read(OUT/'sealed.json')
    assert files['protocol']==digest(OUT/'protocol.json') and files['files'].keys()==inputs.keys()
    locked={}
    for i,h in files['files'].items():
        f=OUT/'blind'/(i+'.json')
        assert digest(f)==h
        r=read(f)
        assert r['keys']==inputs[i][0] and r['protocol']==files['protocol']
        locked[i]=r
    fp=''.join(digest(p1.LEGACY/name) for name in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    prior=read(OLD/'report.json')
    assert fp==prior['scoring']==read(BASE/'metrics/C.json')['scoring_implementation']
    assert digest(OLD/'paired.json')==prior['pairs'] and prior['timeouts']==0
    paired=read(OLD/'paired.json')
    refs={r['id']:r for r in lines(SIM/'phase1_cases.jsonl') if r['split']=='dev_mine'}
    assert refs.keys()==inputs.keys()==paired.keys()
    def one(i):
        ref=refs[i]
        row=locked[i]
        vals={}
        for k,answer in row['answers'].items():
            before=paired[i]['scores'][k]
            assert not before['timeout']
            if not answer['applied']:
                assert answer['code']==inputs[i][1][k]['code'] and not answer['visual_ok']
                after=before
            else:
                text=answer['code']
                dst=OUT/'scores'/(sha(ref['step_sha256']+fp+text)+'.json')
                if not dst.exists():
                    path=Path(ref['step_path']).resolve()
                    assert path.is_relative_to(Path('/data/lzh')) and 'holdout' not in path.parts and digest(path)==ref['step_sha256']
                    enc=base64.b64encode(path.read_bytes()).decode()
                    m=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+text+'\n```',enc)
                    timeout=m.get('status')=='scoring_timeout'
                    pin(dst,dict(**{t:0 if timeout else m[t] for t in FIELDS},timeout=timeout))
                after=read(dst)
            vals[k]=dict(original=before,cut=after,guarded=after if answer['visual_ok'] else before)
        return i,{a:vals[k] for a,k in row['keys'].items()}
    results={}
    with ThreadPoolExecutor(4) as pool:
        for i,r in pool.map(one,sorted(inputs)):
            results[i]=r
            state('occt',len(results))
    pin(OUT/'paired.json',results)
    info={}
    for arm in NAMES:
        def v(k,f):return np.asarray([r[arm][k][f] for r in results.values()],float)
        opts=[row['answers'][row['keys'][arm]] for row in locked.values()]
        scores={k:{f:summary(v('original',f),v(k,f)) for f in FIELDS} for k in ('cut','guarded')}
        assert all(np.isfinite(v(k,f)).all() and v(k,f).min()>=0 and v(k,f).max()<=1.000001
                   for f in FIELDS for k in ('original','cut','guarded'))
        baseline=read(MINE/'report.json')['methods']['combined']
        for f in FIELDS:
            assert abs(scores['cut'][f]['old']-baseline[f]['new' if arm=='current' else 'old'])<1.e-9
        info[arm]=dict(metrics=scores,attempted=sum(v['attempted']>0 for v in opts),changed=sum(v['applied']>0 for v in opts),
            guarded=sum(v['visual_ok'] for v in opts),status=dict(Counter(v['status'] for v in opts)),timeouts=int(v('cut','timeout').sum()))
    m=info['current']['metrics']['cut']
    passed=m[NORM]['delta']>=.010 and m[NORM]['ci95'][0]>0 and all(m[f]['delta']>=0 for f in ('valid_single',RAW,SCALE)) and all(not x['timeouts'] for x in info.values())
    pin(OUT/'report.json',dict(n=200,passed=bool(passed),status='completed',protocol=files['protocol'],seal=digest(OUT/'sealed.json'),
        pairs=digest(OUT/'paired.json'),scoring=fp,arms=info))


def run():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    state('verify')
    photos,records=inputs()
    models=vote.predictors()
    vote.check(models)
    pin(OUT/'protocol.json',dict(n=200,source=SOURCE,split=digest(SIM/'split_audit.json'),images=digest(SIM/'phase1_cases.jsonl'),
        scripts={k:digest(Path(k+'.py')) for k in ('iter66_voted','iter66_mine','iter54_repeat','iter55_cut','iter60_trial',
                 'iter2_bank','iter32_grid','iter11_pose','iter2_index','iter46_exact','iter51_box')},
        scope='Same 200 Dev-Mine, retrieval only. Prior pose+geometry or prior visual. No validation or official test.',
        main='Round 54 cuts on round 18 combined retrieval. Apply in correct pose and original registered scale. Keep all volume, connectivity and single solid guards.',
        secondary='Visual override requires value gain >.003 and reg loss <=.015. Also report both options for original visual retrieval.',
        gate='Primary Norm mean delta >=.010, lower95 >0, non-decreasing Raw, Scale and valid single; zero timeouts. No automatic promotion.'))
    if not (OUT/'sealed.json').exists():prepare(photos,records,models)
    state('compare')
    assess(records)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    os.umask(0o077)
    os.nice(13)
    for k in ('blind','scores'):(OUT/k).mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                state('completed',200)
            except Exception:
                state('attention_required')
                raise

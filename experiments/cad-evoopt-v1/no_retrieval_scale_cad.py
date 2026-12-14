"""Matched-budget scale test at program level. Prior image-based decisions are immutable."""
import os,sys,subprocess,fcntl,time,base64
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from bench_manifest import MAN,RUN,read,lines,digest,publish
from iter2_joint import pin,sha,FIELDS,NORM,RAW,SCALE,BASE
from no_retrieval_response import policy,rows_and_records,ROOT,OUT as SRC,SOURCE,SOURCES,choose
import no_retrieval_response_cad as cad

OUT=ROOT/'dev_scale_v1'
FIT=ROOT/'scale64_v1'
ARMS=('original_42','expanded_42','original_731','expanded_731','small_mean','large_mean')
SEEDS=(42,731)


def state(phase,**kw):
    publish(OUT/'progress.json',dict(phase=phase,pid=os.getpid(),time=time.time(),**kw))


def protocol():
    assert read(SRC/'protocol.json')==policy()
    assert read(SRC/'geometry.json')['protocol']==digest(SRC/'protocol.json')
    assert read(FIT/'sealed.json')['protocol']==digest(FIT/'protocol.json')
    assert read(FIT/'summary.json')['seal']==digest(FIT/'sealed.json')
    return dict(n=60,retrieval=False,models=digest(FIT/'sealed.json'),photos=digest(MAN/'image_dev.jsonl'),
        reference=digest(SOURCE/'sealed.json'),geometry=digest(SRC/'geometry.json'),arms=list(ARMS),
        code={n:digest(Path(n)) for n in [Path(__file__).name,'no_retrieval_response_cad.py',
            'no_retrieval_response.py','no_retrieval_scale_train.py','no_retrieval_ordered.py']},
        primary='Average per-item Norm over seeds. Large minus small >=.005, both seed gains positive, paired CI lower >0, no mean loss in Raw/Scale/single, no timeouts.',
        secondary='Compare ensemble programs vs prior. Keep an incumbent unless the new program improves visual score >.005 with neither silhouette nor wire losing more than .005. Compare guarded and unconstrained head to head, no grade-based fallback.')


def protect(old,new):
    return new['score']>old['score']+.005 and all(new[k]>=old[k]-.005 for k in ('reg','wire'))


def predict():
    import torch
    from safetensors.torch import load_file
    from no_retrieval_fit64 import Fine,field,image
    torch.set_num_threads(5)
    base=dict(score=.8,reg=.85,wire=.76)
    assert not protect(base,base) and protect(base,dict(base,score=.82))
    assert not protect(base,dict(base,score=.82,reg=.7)) and not protect(base,dict(base,score=.82,wire=.7))
    rows,rec=rows_and_records()
    geo=read(SRC/'geometry.json')['rows']
    x=torch.from_numpy(np.stack([image(q)[0] for q in rows]))
    net=Fine().eval()
    model=read(FIT/'sealed.json')['weights']
    outputs={}
    for k,h in model.items():
        state('fields',mode=k)
        f=FIT/k/'field.safetensors'
        assert digest(f)==h
        net.load_state_dict(load_file(str(f)),strict=True)
        outputs[k]=field(net,x,'cpu').numpy()
    for g,k in [('original','small_mean'),('expanded','large_mean')]:
        outputs[k]=sum(outputs[f'{g}_{seed}'] for seed in SEEDS)*.5
    assert set(outputs)==set(ARMS)
    assert all(v.shape==(60,64,64,64) and np.isfinite(v).all() for v in outputs.values())
    # The imported, frozen builder writes only into this run in this process.
    cad.OUT=OUT
    cad.REMAKE=ARMS
    pin(OUT/'predict_policy.json',protocol())
    pin(OUT/'fixed.json',dict(protocol=digest(OUT/'predict_policy.json'),baseline=digest(SOURCE/'sealed.json')))
    state('rebuild')
    cad.remake(rows,rec,geo,outputs)


def select():
    sig=read(OUT/'sealed.json')
    assert sig['protocol']==digest(OUT/'predict_policy.json') and read(OUT/'predict_policy.json')==protocol()
    _,src=rows_and_records()
    assert set(sig['rows'])==set(ARMS) and all(set(t)==set(src) for t in sig['rows'].values())
    chosen={}
    for i,o in src.items():
        t,j=choose(o)['union']
        prior=o[t]['pool'][j]
        selected={'prior':prior['sha']}
        for k in ARMS:
            f=OUT/'blind'/k/(i+'.json')
            assert digest(f)==sig['rows'][k][i]
            r=read(f)
            assert r['policy']==sig['protocol'] and r['id']==i and r['mode']==k
            allp=dict(p32=o['p32'],p64=r['p64'],extra=r['extra'])
            assert choose(allp)['union']==r['choice']
            tag,key=r['choice']
            m=allp[tag]['pool'][key]
            assert m['sha']==r['sha']==sha(m['code'])
            selected[k]=m['sha']
            if k.endswith('_mean'):selected[k+'_protected']=m['sha'] if protect(prior,m) else prior['sha']
        chosen[i]=selected
    pin(OUT/'choices.json',dict(seal=digest(OUT/'sealed.json'),rows=chosen))


def score():
    assert protocol()==read(OUT/'predict_policy.json')
    picked=read(OUT/'choices.json')
    assert picked['seal']==digest(OUT/'sealed.json')
    _,old=rows_and_records()
    ids=sorted(picked['rows'])
    assert len(ids)==60 and set(ids)==set(old)
    from score_stage import p1
    fp=''.join(digest(p1.LEGACY/k) for k in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==read(BASE/'metrics/C.json')['scoring_implementation']
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    assert set(ids)==set(refs)
    meta=read(SOURCE/'summary.json')
    assert meta['seal']==digest(SOURCE/'sealed.json')
    known={}
    for tag,p in SOURCES.items():
        assert digest(p/'paired.json')==meta['scores'][tag] and read(p/'summary.json')['scoring']==fp
        raw=read(p/'paired.json')
        for i in ids:
            for k,m in old[i][tag]['pool'].items():known[i,m['sha']]=raw[i][k]
    sig=read(OUT/'sealed.json')
    def one(i):
        ref=refs[i]
        path=Path(ref['step_path'])
        assert path.resolve()==Path('/data/lzh/rsi/readonly_eval/splits/dev_steps')/(i+'.step') and digest(path)==ref['step_sha256']
        values={}
        for k,h in picked['rows'][i].items():
            if (i,h) in known:
                values[h]=known[i,h]
                continue
            if h in values:continue
            name=k.removesuffix('_protected')
            f=OUT/'blind'/name/(i+'.json')
            assert digest(f)==sig['rows'][name][i]
            r=read(f)
            tag,key=r['choice']
            code=r[tag]['pool'][key]['code']
            assert sha(code)==h
            cache=OUT/'metrics'/i/(sha(ref['step_sha256']+fp+code)+'.json')
            if not cache.exists():
                a=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',base64.b64encode(path.read_bytes()).decode())
                pin(cache,dict(**{j:a[j] for j in FIELDS},timeout=bool(a.get('scoring_timeout') or a.get('status')=='scoring_timeout')))
            values[h]=read(cache)
        assert all(0<=v[f]<=1.000001 for v in values.values() for f in FIELDS)
        return i,{k:values[v] for k,v in picked['rows'][i].items()}
    result={}
    with ThreadPoolExecutor(12) as pool:
        for job in as_completed([pool.submit(one,i) for i in ids]):
            i,m=job.result()
            result[i]=m
            state('score',n=len(result))
    pin(OUT/'paired.json',result)
    def vals(k,f=NORM):return np.array([result[i][k][f] for i in ids],float)
    def mean(g,f=NORM):return np.mean([vals(g+'_'+str(s),f) for s in SEEDS],axis=0)
    boot=np.random.default_rng(42).integers(60,size=(10000,60))
    def compare(u,v):
        d=u-v
        return dict(delta=float(d.mean()),ci95=np.quantile(d[boot].mean(1),[.025,.975]).tolist(),
            wins=int((d>1e-6).sum()),losses=int((d< -1e-6).sum()),high_hurt=int(((v>=.78)&(d<-.08)).sum()))
    tab={k:dict(**{f:float(vals(k,f).mean()) for f in FIELDS},timeouts=int(vals(k,'timeout').sum()),vs_prior=compare(vals(k),vals('prior'))) for k in result[ids[0]]}
    assert all(abs(tab['prior'][f]-meta['arms']['union'][f])<1e-8 for f in FIELDS)
    main=compare(mean('expanded'),mean('original'))
    per={str(s):compare(vals('expanded_'+str(s)),vals('original_'+str(s))) for s in SEEDS}
    passed=main['delta']>=.005 and main['ci95'][0]>0 and all(v['delta']>0 for v in per.values())
    passed=passed and not any(v['timeouts'] for v in tab.values()) and all(mean('expanded',f).mean()>=mean('original',f).mean() for f in [RAW,SCALE,'valid_single'])
    pin(OUT/'summary.json',dict(n=60,primary=main,primary_pass=passed,per_seed=per,arms=tab,scoring=fp,
        protection={k:compare(vals(k+'_protected'),vals(k)) for k in ['small_mean','large_mean']},
        choices=digest(OUT/'choices.json'),pairs=digest(OUT/'paired.json')))
    state('done',n=60)


if __name__=='__main__':
    assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
    os.umask(0o077)
    OUT.mkdir(exist_ok=True,parents=True)
    if sys.argv[1:]==['score']:score()
    else:
        assert not sys.argv[1:]
        with (OUT/'driver.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (OUT/'sealed.json').exists():predict()
            if not (OUT/'choices.json').exists():select()
            if not (OUT/'summary.json').exists():subprocess.run([sys.executable,'-Bu',__file__,'score'],check=True)

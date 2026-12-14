"""Measure whether a frozen local residual actually changes final CAD on Dev60."""
import os,sys,subprocess,base64,fcntl,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from bench_manifest import RUN,MAN,lines,digest,read,publish
from iter2_joint import BASE,pin,sha,FIELDS,NORM,SCALE,RAW
from no_retrieval_response import (ROOT,OUT as OLD,CACHE,SOURCE,policy,rows_and_records,choose,
    grid_file,save_array)
from no_retrieval_response_cad import rescore,assemble,make,mass

OUT=ROOT/'dev_detail_v1'
FIT=ROOT/'detail128_v1'
CACHE_DIR=CACHE.parent/OUT.name
ARMS=('aligned','detail','shape')


def status(phase,**kw):
    publish(OUT/'progress.json',dict(phase=phase,pid=os.getpid(),time=time.time(),**kw))


def protocol():
    assert read(OLD/'protocol.json')==policy()
    assert read(OLD/'geometry.json')['protocol']==digest(OLD/'protocol.json')
    assert read(FIT/'sealed.json')['protocol']==digest(FIT/'protocol.json')
    return dict(training=digest(FIT/'sealed.json'),prior=digest(OLD/'protocol.json'),
        geometry=digest(OLD/'geometry.json'),manifest=digest(MAN/'image_dev.jsonl'),
        arms=list(ARMS),n=60,retrieval=False,scripts={p:digest(Path(p)) for p in
        (Path(__file__).name,'no_retrieval_response_cad.py','no_retrieval_response.py',
         'no_retrieval_detail_net.py','no_retrieval_detail_data.py')},
        primary='Aligned 64 vs original union: >=.005 Norm, positive lower paired CI, no Scale/Raw/validity losses, no timeout or drop >.08 from >=.78.',
        contrasts='Does 128px improve on aligned? Does aligned outperform shape alone? Fixed candidates and re-synthesized. Never change fresh128.')


def fields():
    import torch
    from safetensors.torch import load_file
    from no_retrieval_fit64 import load,image
    from no_retrieval_detail_net import Refine,predict
    from no_retrieval_detail_data import encode
    from no_retrieval_detail_train import protocol as trained
    assert trained()==read(FIT/'protocol.json')
    assert torch.cuda.device_count()==1 and 'A6000' in torch.cuda.get_device_name() and torch.cuda.mem_get_info()[0]>40*2**30
    torch.cuda.set_per_process_memory_fraction(.5)
    torch.set_num_threads(2)
    rows,_=rows_and_records()
    sig=read(FIT/'sealed.json')
    prior=load('cuda')
    x=torch.from_numpy(np.stack([image(q)[0] for q in rows]))
    hi=torch.from_numpy(np.stack([encode(q['images']) for q in rows]))
    hashes={}
    for mode in ARMS:
        status('inference',mode=mode)
        path=FIT/mode/'residual.safetensors'
        assert digest(path)==sig['models'][mode]
        head=Refine(mode).eval()
        head.load_state_dict(load_file(str(path)))
        p=predict(prior,head.cuda(),x,hi,'cuda').numpy()
        assert p.shape==(60,64,64,64) and np.isfinite(p).all()
        dest=CACHE_DIR/(mode+'.npy')
        save_array(dest,p)
        hashes[mode]=digest(dest)
    pin(OUT/'fields.json',dict(protocol=digest(OUT/'protocol.json'),files=hashes,ids=[q['id'] for q in rows]))


def reconstruct():
    rows,rec=rows_and_records()
    feat=read(OUT/'fields.json')
    assert feat['ids']==[r['id'] for r in rows] and feat['protocol']==digest(OUT/'protocol.json')
    src=read(OLD/'geometry.json')['rows']
    mass.OUT=OUT
    worker=mass.sandbox()
    for a in ARMS:
        assert digest(CACHE_DIR/(a+'.npy'))==feat['files'][a]
    vox={k:np.load(CACHE_DIR/(k+'.npy'),allow_pickle=False) for k in ARMS}
    def one(j):
        row=rows[j]
        i=row['id']
        path=OUT/'blind'/(i+'.json')
        if not path.exists():
            grids={}
            for s,h in src[i].items():
                f=grid_file(i,s)
                assert digest(f)==h
                g=np.load(f,allow_pickle=False)
                grids[s]=g if g.size else None
            obj=rec[i]
            low=obj['p32']
            codes={}
            def store(arm,key,pool):
                t,k=key
                m=pool[t]['pool'][k]
                assert sha(m['code'])==m['sha']
                codes[arm]=dict(sha=m['sha'],source=t+'_'+k,code=m['code'])
            store('original',choose(obj)['union'],obj)
            for name in ARMS:
                v=vox[name][j]
                store('fixed_'+name,rescore(obj,grids,v),obj)
                pair={k:low['pool'][k].copy() for k in ['C','anchored']}
                new=dict(p32=low,p64=assemble(row,v,worker,pair),extra=make(row,v,worker,low))
                store(name,choose(new)['union'],new)
            pin(path,dict(id=i,fields=digest(OUT/'fields.json'),choices=codes))
        return i,digest(path)
    seen={}
    with ThreadPoolExecutor(10) as work:
        for f in as_completed([work.submit(one,j) for j in range(60)]):
            i,s=f.result()
            seen[i]=s
            status('predict',n=len(seen))
    pin(OUT/'sealed.json',dict(protocol=feat['protocol'],fields=digest(OUT/'fields.json'),rows=seen))


def score():
    lock=read(OUT/'sealed.json')
    assert lock['protocol']==digest(OUT/'protocol.json') and lock['fields']==digest(OUT/'fields.json')
    programs={}
    for i,s in lock['rows'].items():
        path=OUT/'blind'/(i+'.json')
        assert digest(path)==s
        tmp=read(path)
        assert tmp['fields']==lock['fields'] and tmp['id']==i
        assert set(tmp['choices'])=={'original',*ARMS,*['fixed_'+k for k in ARMS]}
        assert all(m['sha']==sha(m['code']) for m in tmp['choices'].values())
        programs[i]=tmp['choices']
    from score_stage import p1
    fp=''.join(digest(p1.LEGACY/k) for k in ['cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'])
    assert fp==read(BASE/'metrics/C.json')['scoring_implementation']
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    assert set(refs)==set(programs) and len(refs)==60
    def one(i):
        ref=refs[i]
        path=Path(ref['step_path'])
        assert path.resolve()==Path('/data/lzh/rsi/readonly_eval/splits/dev_steps')/(i+'.step') and digest(path)==ref['step_sha256']
        truth=base64.b64encode(path.read_bytes()).decode()
        out={}
        for k,m in programs[i].items():
            code=m['code']
            f=OUT/'scores'/i/(sha(ref['step_sha256']+fp+code)+'.json')
            if not f.exists():
                a=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',truth)
                pin(f,dict(**{q:a[q] for q in FIELDS},timeout=bool(a.get('scoring_timeout') or a.get('status')=='scoring_timeout')))
            out[k]=dict(**read(f),source=m['source'],sha=m['sha'])
            assert all(0<=out[k][q]<=1.000001 for q in FIELDS)
        return i,out
    records={}
    with ThreadPoolExecutor(10) as pool:
        for job in as_completed([pool.submit(one,i) for i in programs]):
            i,z=job.result()
            records[i]=z
            status('score',n=len(records))
    pin(OUT/'paired.json',records)
    ids=sorted(records)
    def val(a,k=NORM):return np.array([records[i][a][k] for i in ids],float)
    boot=np.random.default_rng(42).integers(60,size=(10000,60))
    def compare(a,b):
        d=val(a)-val(b)
        return dict(delta=float(d.mean()),ci95=np.quantile(d[boot].mean(1),[.025,.975]).tolist(),
            wins=int((d>1.e-6).sum()),losses=int((d< -1.e-6).sum()),high_hurt=int(((d<-.08)&(val(b)>=.78)).sum()),
            changes=sum(records[i][a]['sha']!=records[i][b]['sha'] for i in ids))
    arms={a:dict(**{k:float(val(a,k).mean()) for k in FIELDS},timeouts=int(val(a,'timeout').sum()),vs_old=compare(a,'original')) for a in records[ids[0]]}
    for a in ARMS:arms[a]['vs_fixed']=compare(a,'fixed_'+a)
    m=read(SOURCE/'summary.json')
    assert m['seal']==digest(SOURCE/'sealed.json')
    a,b=arms['aligned'],arms['original']
    drift={k:b[k]-m['arms']['union'][k] for k in FIELDS}
    d=a['vs_old']
    ok=d['delta']>=.005 and d['ci95'][0]>0 and not d['high_hurt'] and not a['timeouts'] and not b['timeouts']
    ok=ok and all(a[k]>=b[k] for k in [SCALE,RAW,'valid_single']) and max(map(abs,drift.values()))<1e-6
    pin(OUT/'summary.json',dict(n=60,arms=arms,primary_pass=ok,scoring=fp,replay_drift=drift,
        detail_vs_aligned=compare('detail','aligned'),aligned_vs_shape=compare('aligned','shape'),
        seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json')))
    status('complete',n=len(ids))


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    if sys.argv[1:]==['fields']:
        assert read(OUT/'protocol.json')==protocol()
        fields()
    elif sys.argv[1:]==['score']:
        assert read(OUT/'protocol.json')==protocol()
        score()
    else:
        assert not os.environ.get('CUDA_VISIBLE_DEVICES') and len(sys.argv)==1
        OUT.mkdir(exist_ok=True,parents=True)
        with (OUT/'driver.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
            pin(OUT/'protocol.json',protocol())
            if not (OUT/'fields.json').exists():
                from no_retrieval_detail_train import free
                g=free()
                assert g
                subprocess.run([sys.executable,'-Bu',__file__,'fields'],check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g[0]))
            if not (OUT/'sealed.json').exists():reconstruct()
            if not (OUT/'summary.json').exists():subprocess.run([sys.executable,'-Bu',__file__,'score'],check=True)

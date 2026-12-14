"""Dev-only disconnected sections. Verify solid count and rasterized material before scoring."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import fcntl,os,subprocess,sys
import numpy as np
from bench_manifest import RUN,MAN,digest,lines,read,publish
from iter2_joint import pin
import no_retrieval_common as prev
from no_retrieval_fork import cp
from no_retrieval_multibody import propose,self_test
from no_retrieval_fit64 import predict
from no_retrieval_data64 import STEP

OUT=RUN/'no_retrieval/dev_sections_v1'
SCRIPTS=prev.SCRIPTS+['no_retrieval_multibody.py','no_retrieval_layers.py','no_retrieval_extrude.py',
         'no_retrieval_carve.py','no_retrieval_revolve.py',Path(__file__).name]


def smoke(bridge):
    cases=self_test(return_cases=True)
    def one(j):
        g=cases[j]
        q=propose(g,1.)[0]
        exp=np.ptp(np.argwhere(g),axis=0)+1
        m=bridge.sandbox_run(dict(exec_render=True,render_views=False,code=q['code'],cand_timeout=90),timeout=145)
        r=m.get('report',{})
        dev=float(np.max(abs(np.asarray(r.get('dimensions',[-1]))-exp)))
        mass=abs(float(r.get('volume',0))/g.sum()-1)
        return dict(j=j,volume_error=float(mass),max_dim_error=dev,valid=bool(r.get('valid_single')),
                    passed=bool(m.get('ok') and r.get('valid_single') and dev<.12 and mass<.035))
    with ThreadPoolExecutor(5) as ex:trials=list(ex.map(one,range(len(cases))))
    pin(OUT/'smoke.json',dict(n=len(trials),passed=sum(r['passed'] for r in trials),trials=trials))
    assert all(r['passed'] for r in trials) and len(trials)==30


def test():
    rows=lines(MAN/'image_dev.jsonl')
    last=prev.OUT
    lock=read(last/'sealed.json')
    assert lock['protocol']==digest(last/'protocol.json')
    assert len(rows)==60 and all(set(r)=={'id','images'} for r in rows)
    assert set(lock['rows'])=={r['id'] for r in rows}
    assert read(last/'protocol.json')['retrieval'] is False
    prev.mass.OUT=OUT
    bridge=prev.mass.sandbox()
    if not (OUT/'smoke.json').exists():smoke(bridge)
    assert read(OUT/'smoke.json')['passed']==30
    data,wh=predict(rows)
    assert wh==read(last/'protocol.json')['hints']
    pin(OUT/'protocol.json',dict(n=60,retrieval=False,parents=digest(prev.OLD/'sealed.json'),prior=digest(last/'sealed.json'),
        hints=wh,smoke=digest(OUT/'smoke.json'),scripts={p:digest(Path(p)) for p in SCRIPTS},
        primary='expanded vs union, only new candidate type is linked disconnected sections with thin caps. Same 64-grid selector as prior expanded. fine vs expanded holds ranking fixed.',
        goal='paired mean Norm gain >=.005, no raw, scale or validity decrease, no high harm >.08 from .78+, no timeouts'))
    sig=digest(OUT/'protocol.json')
    src=prev.SOURCES['p32']
    hashes=read(src/'sealed.json')['rows']
    assert digest(src/'sealed.json')==read(prev.OLD/'sealed.json')['parents']['p32']
    def one(j):
        row=rows[j];i=row['id']
        out=OUT/'blind'/(i+'.json')
        if out.exists():
            assert read(out)['protocol']==sig
            return i,digest(out)
        ref=last/'blind'/(i+'.json')
        assert digest(ref)==lock['rows'][i]
        prior=read(ref)
        pool={k:v for k,v in prior['pool'].items() if k not in prior['new']}
        feat={k:prior['features'][k] for k in pool}
        base=src/'blind'/(i+'.json')
        assert digest(base)==hashes[i]
        base=read(base)['pool']['C']
        span=float(cp.image_boxes(row['images'])[:,2:].max())
        refs=[prev.interior(p) for p in row['images']]
        add=[]
        tried=[]
        for num,q in enumerate(propose(data[j],STEP)):
            k='sections'+str(num)
            tried.append(k)
            m=prev.measure(bridge,row,q['code'],False)
            if not m or m['span']<=0:continue
            ratio,ex,c=prev.targets(base,m)
            a=prev.measure(bridge,row,prev.reframe(m,ratio,c['anchor_span']))
            if not a or not np.allclose(a['dimensions'],ex,rtol=1.e-4,atol=1.e-6):continue
            if not np.allclose(a['center'],c['anchor_span'],atol=1.e-5*max(ex)):continue
            if any(a['sha']==u['sha'] for u in pool.values()):continue
            pool[k]=a
            add.append(k)
            feat[k]=prev.assess(bridge,a,data[j],span,refs)
        arms=prev.rank(pool,feat,prior['arms']['union'],add)
        assert arms['fine']==prior['arms']['fine']
        pin(out,dict(protocol=sig,id=i,arms=arms,pool=pool,features=feat,tried=tried,new=add))
        return i,digest(out)
    done={}
    with ThreadPoolExecutor(6) as ex:
        for f in as_completed([ex.submit(one,j) for j in range(60)]):
            i,h=f.result()
            done[i]=h
            publish(OUT/'progress.json',dict(phase='predict',n=len(done),pid=os.getpid()))
    pin(OUT/'sealed.json',dict(rows=done,protocol=sig))


if __name__=='__main__':
    assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
    os.umask(0o077)
    if sys.argv[1:]==['score']:
        prev.OUT,prev.SCRIPTS=OUT,SCRIPTS
        prev.score()
    else:
        with (OUT/'driver.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (OUT/'sealed.json').exists():test()
            if not (OUT/'summary.json').exists():
                subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'score'],check=True)

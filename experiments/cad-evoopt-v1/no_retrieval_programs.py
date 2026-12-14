"""Turn learned occupancy into new CAD programs. No program bank or target access while selecting."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import os,sys,fcntl,subprocess
import numpy as np
from bench_manifest import RUN,MAN,digest,lines,publish,read
from iter2_joint import pin,sha,NORM,RAW,FIELDS
from no_retrieval_fork import OUT as SOURCE,measure,cp
from no_retrieval_datum import OUT as PRIOR,targets,reframe
import no_retrieval_mass as mass
from no_retrieval_extrude import propose as extrude
from no_retrieval_revolve import propose as spin


def assemble(row,hint,bridge,pool):
    i=row['id']
    base=pool['C']
    orig=pool['anchored']
    span=float(cp.image_boxes(row['images'])[:,2:].max())
    low=hint if len(hint)==32 else hint.reshape(32,2,32,2,32,2).mean((1,3,5))
    step=256.*np.sqrt(2.)/len(hint)
    def quality(rec):
        grid=mass.grid(bridge,rec,span/rec['span'])
        return mass.overlap(grid,low) if grid is not None else None
    orig['material']=quality(orig)
    events={}
    for kind,propose in (('extrude',extrude),('spin',spin)):
        for j,q in enumerate(propose(hint,step)):
            key=kind+str(j)
            code=q['code']
            rec=events[key]=dict(axis=q['axis'],fit=q['score'],code_sha256=sha(code),status='invalid')
            m=measure(bridge,row,code,False)
            if not m or m['span']<=0:continue
            rec['status']='unaligned'
            ratio,expect,centers=targets(base,m)
            corrected=reframe(m,ratio,centers['anchor_span'])
            a=measure(bridge,row,corrected)
            if a is None or not np.allclose(a['dimensions'],expect,rtol=1e-4,atol=1e-6):continue
            if not np.allclose(a['center'],centers['anchor_span'],atol=1e-5*max(expect)):continue
            a['material']=quality(a)
            rec['status']='valid'
            pool[key]=a
    origin=orig['material']
    arms=dict(C='C',anchored='anchored')
    selected=[]
    for k,m in pool.items():
        if k in ('C','anchored'):continue
        sil=m['reg']-orig['reg']
        view=m['score']-orig['score']
        diff=m['material']-origin if m['material'] is not None and origin is not None else None
        if diff is not None:
            selected.append((k,diff,view,sil))
    def winner(which):
        good=[]
        for k,d,v,s in selected:
            if which in ('spin','extrude') and not k.startswith(which):continue
            if which=='material':
                if d>.03:good.append((d,k))
            elif which=='visual':
                if v>.010 and s>-.015:good.append((v,k))
            elif s>-.020 and v>-.025 and d>.025 and v+.30*d>.018:
                good.append((v+.30*d,k))
        return max(good,default=(0,'anchored'))[1]
    for key in ('spin','extrude','visual','material','guarded'):
        arms[key]=winner(key)
    return dict(id=i,pool=pool,arms=arms,events=events)


def run(n,out):
    rows=lines(MAN/'image_dev.jsonl')
    assert len(rows)==60 and all(set(q)=={'images','id'} and len(q['images'])==8 for q in rows)
    src={}
    for p in [SOURCE,PRIOR]:
        m=read(p/'sealed.json')
        assert m['protocol']==digest(p/'protocol.json') and read(p/'protocol.json')['retrieval'] is False
        assert set(m['rows'])=={r['id'] for r in rows}
        src[p]=m['rows']
    if n==32:hints,_,weights=mass.hints(rows)
    else:
        from no_retrieval_fit64 import predict
        hints,weights=predict(rows)
    assert np.isfinite(hints).all() and hints.shape==(60,n,n,n)
    mass.OUT=out
    worker=mass.sandbox()
    pin(out/'protocol.json',dict(dataset='Dev-Evolve 60',retrieval=False,weights=weights,n=n,
        manifest=digest(MAN/'image_dev.jsonl'),parents=[digest(d/'sealed.json') for d in src],
        primary='guarded vs anchored. Norm gain >= .01, no loss of Raw, no timeout, all valid.',
        selection='sil>-.020, visual>-.025, material>.025 and visual+.30*material>.018, all as paired changes',
        code={p:digest(Path(p)) for p in ('no_retrieval_programs.py','no_retrieval_extrude.py','no_retrieval_revolve.py',
            'no_retrieval_mass.py','no_retrieval_audit.py','no_retrieval_datum.py','iter28_prism.py')}))
    h=digest(out/'protocol.json')
    def get(p,i):
        f=p/'blind'/(i+'.json')
        assert digest(f)==src[p][i]
        return read(f)
    def one(j):
        row=rows[j]
        i=row['id']
        path=out/'blind'/(i+'.json')
        if not path.exists():
            a,b=get(SOURCE,i),get(PRIOR,i)
            start={**a['pool'][a['arms']['guarded']],**b['pool'][b['arms']['guarded']]}
            assert start['sha']==sha(start['code'])
            data=assemble(row,hints[j],worker,dict(C=a['pool']['C'],anchored=start))
            pin(path,dict(protocol=h,**data))
        assert read(path)['protocol']==h
        return i,digest(path)
    sealed={}
    with ThreadPoolExecutor(10) as ex:
        for f in as_completed([ex.submit(one,j) for j in range(60)]):
            i,k=f.result()
            sealed[i]=k
            publish(out/'progress.json',dict(n=len(sealed),phase='predict',pid=os.getpid()))
    pin(out/'sealed.json',dict(protocol=h,rows=sealed))


def compare(out):
    from no_retrieval_audit import audit
    audit(out)
    sealed=read(out/'sealed.json')
    objs={i:read(out/'blind'/(i+'.json')) for i in sorted(sealed['rows'])}
    scores=read(out/'paired.json')
    rng=np.random.default_rng(42).integers(60,size=(10000,60))
    def metrics(arm,f):
        return np.array([scores[i][r['arms'][arm]][f] for i,r in objs.items()],float)
    arms={}
    base=metrics('anchored',NORM)
    for arm in next(iter(objs.values()))['arms']:
        delta=metrics(arm,NORM)-base
        arms[arm]=dict(**{k:float(metrics(arm,k).mean()) for k in FIELDS},delta=float(delta.mean()),
            ci95=np.quantile(delta[rng].mean(1),[.025,.975]).tolist(),timeout=int(metrics(arm,'timeout').sum()),
            changes=sum(v['arms'][arm]!='anchored' for v in objs.values()),wins=int((delta>1e-6).sum()),
            losses=int((delta< -1e-6).sum()),high_hurt=int(((base>=.78)&(delta<-.08)).sum()))
    ceiling=np.array([max(s[NORM] for k,s in scores[i].items() if k!='C') for i in objs])
    events=[(k,e) for v in objs.values() for k,e in v['events'].items()]
    a=arms['guarded']
    pin(out/'comparison.json',dict(n=60,arms=arms,primary_pass=a['delta']>=.01 and a[RAW]>=arms['anchored'][RAW]
        and not a['timeout'] and a['valid_single']==1.,oracle_mean=float(ceiling.mean()),
        upper_gain_05=int((ceiling>base+.05).sum()),coverage=sum(len(t['pool'])>2 for t in objs.values()),
        trials={kind:[sum(k.startswith(kind) and (not success or e['status']=='valid') for k,e in events)
                for success in [False,True]] for kind in ('extrude','spin')},
        paired=digest(out/'paired.json'),seal=digest(out/'sealed.json')))


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    n=int(sys.argv[1])
    assert n in (32,64)
    out=RUN/f'no_retrieval/dev_programs{n}_v1'
    out.mkdir(parents=True,exist_ok=True)
    if sys.argv[2:]==['score']:compare(out)
    else:
        with (out/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (out/'sealed.json').exists():run(n,out)
            subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),str(n),'score'],check=True)

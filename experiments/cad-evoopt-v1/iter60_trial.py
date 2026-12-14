"""Training-only OCCT trial of pose-matched transferable peer detail."""
import base64,fcntl,os,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from bench_manifest import digest,read,publish,lines
from iter2_joint import BASE,FIELDS,NORM,RAW,SCALE,sha,pin
from iter55_trial import TRAIN,PARENT,cp,execute,append,frame,population
from iter59_combo import OUT as PRIOR,registered,mix,prev
from iter60_merge import check,merge
import iter55_trial as prior_trial

OUT=PRIOR.parent/'peer_physical'
SOURCE='14c808493fcdf63cf6a9a2750a1a7d8e9c29c3a7d9874c7bf20bdfeefafbbe95'
SIZES={'cut':40,'fill':48,'both':40}


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,at=time.time(),pid=os.getpid(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def sample(grid):
    assert digest(PRIOR/'report.json')==SOURCE
    earlier=read(PRIOR/'report.json')
    assert earlier['passed'] and earlier['protocol']==digest(PRIOR/'protocol.json') and earlier['blind']==digest(PRIOR/'blind.json')
    assert read(PRIOR/'protocol.json')['script']==digest(Path('iter59_combo.py'))
    pairs,rows=registered()
    plans=read(PRIOR/'blind.json')['plans']
    assert len(plans)==len(rows)
    assert digest(prior_trial.OUT/'protocol.json')==read(prior_trial.OUT/'report.json')['protocol']
    omitted={t['q'] for t in read(prior_trial.OUT/'protocol.json')['sample']}
    assert len(omitted)==64
    groups={k:[] for k in SIZES}
    effects=0
    for ix,(p,r) in enumerate(zip(pairs,rows,strict=True)):
        if ix%1200==0:state('sample',ix)
        a=grid[p[1:]].astype(float)/255
        cut,_,final,_=mix(a,r)
        add=not np.array_equal(cut,final)
        effects+=int(add)
        if r['q'] in omitted or not (r.get('extra') or add):continue
        label=('both' if r.get('extra') else 'fill') if add else 'cut'
        groups[label].append(dict(label=label,q=r['q'],approved=bool(plans[ix][0]),peers=p[1:].tolist(),cuts=[r['first'],*r['same']] if r.get('extra') else [],
            added=float((final.sum()-cut.sum())/a[0].sum())))
    assert effects==earlier['vs_previous']['protected']
    rng=np.random.default_rng(42)
    subset=[group[j] for name,group in groups.items() for j in rng.choice(len(group),SIZES[name],replace=False)]
    assert len({r['q'] for r in subset})==sum(SIZES.values())
    return subset,{k:len(g) for k,g in groups.items()}


def piece(j,items,lookup,photos,grid):
    item=items[j]
    meta=lookup[item['id']]
    path=(TRAIN/meta['shard']).resolve()
    assert path.is_relative_to(TRAIN/'data/train')
    tb=pq.read_table(path,columns=['uuid','stl_file','cadquery_file'],use_threads=False)
    i=meta['row']
    assert tb.column(0)[i].as_py()==item['id']
    code=tb.column(2)[i].as_py().decode()
    geometry=frame(tb.column(1)[i].as_py(),photos[j,0],grid[j])
    return code,geometry


def construct(bridge,row,fetch,grid):
    a,*peers=row['peers']
    src,geom=fetch(a)
    c,d,vol,step=geom
    base=execute(bridge,src)
    out=dict(original=src,cut=src,final=src,applied=0)
    def fallback(reason):
        return dict(**out,status=reason)
    if not base:return fallback('baseline')
    if (max(abs(np.asarray(base['center'])-c))>.002*d.max() or max(abs(np.asarray(base['dimensions'])-d))>.002*d.max()
        or abs(base['volume']/vol-1)>.02):return fallback('frame')
    cell=grid[a].astype(float)/255
    initial=cell.sum()
    prev_volume=base['volume']
    for votes in row['cuts']:
        code=append(out['cut'],votes,c,step)
        cell=prev.vote(cell,votes)
        result=execute(bridge,code)
        if result is None:return fallback('cut_failed')
        frac=1.-result['volume']/base['volume']
        if result['volume']>=(1-1.e-6)*prev_volume or frac>.300001 or abs(frac-(1-cell.sum()/initial))>.02:
            return fallback('cut_volume')
        out['cut']=out['final']=code
        out['applied']+=1
        prev_volume=result['volume']
    if row['label']=='cut':return dict(**out,status='cut_only')
    b,f=fetch(peers[0])
    z,h=fetch(peers[1])
    code=merge([src,b,z],[geom,f,h])
    for votes in row['cuts']:code=append(code,votes,c,step)
    merged=execute(bridge,code)
    if merged is None:return fallback('intersection_or_fuse')
    added=(merged['volume']-prev_volume)/base['volume']
    removed=1.-prev_volume/base['volume']
    out['actual_added']=added
    if added<1.e-6 or added+removed>.300001 or abs(added-row['added'])>.02:
        return fallback('added_volume')
    out['final']=code
    return dict(**out,status='merged')


def prepare(bridge,sample,items,grid):
    photos=prev.s.features()
    lookup={r['id']:r for r in lines(PARENT)}
    key=digest(OUT/'protocol.json')
    def fetch(j):return piece(j,items,lookup,photos,grid)
    def build(k):
        dst=OUT/'blind'/f'{k:03d}.json'
        if not dst.exists():
            r=construct(bridge,sample[k],fetch,grid)
            pin(dst,dict(**r,protocol=key,k=k))
        v=read(dst)
        assert v['k']==k and v['protocol']==key
        return digest(dst)
    hashes=[]
    with ThreadPoolExecutor(5) as workers:
        for h in workers.map(build,range(len(sample))):
            hashes.append(h)
            state('construct',len(hashes))
    pin(OUT/'sealed.json',dict(protocol=key,rows=hashes))


def assess(items,sample):
    from score_stage import p1
    seal=read(OUT/'sealed.json')
    assert seal['protocol']==digest(OUT/'protocol.json') and len(seal['rows'])==len(sample)
    fp=''.join(digest(p1.LEGACY/f) for f in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==read(BASE/'metrics/C.json')['scoring_implementation']==read(prior_trial.OUT/'report.json')['scoring']
    def task(k):
        ref=items[sample[k]['q']]
        src=Path(ref['step_path']).resolve()
        assert src.is_relative_to(Path('/data/lzh')) and 'holdout' not in src.parts and digest(src)==ref['step_sha256']
        step=base64.b64encode(src.read_bytes()).decode()
        f=OUT/'blind'/f'{k:03d}.json'
        assert digest(f)==seal['rows'][k]
        row=read(f)
        def measure(code):
            dst=OUT/'scores'/(sha(ref['step_sha256']+fp+code)+'.json')
            if not dst.exists():
                v=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',step)
                timeout=v.get('status')=='scoring_timeout'
                pin(dst,dict(**{t:0 if timeout else v[t] for t in FIELDS},timeout=timeout))
            return read(dst)
        return dict(label=sample[k]['label'],approved=sample[k]['approved'],status=row['status'],added=row.get('actual_added'),
            **{t:measure(row[t]) for t in ['original','cut','final']})
    pairs=[]
    with ThreadPoolExecutor(4) as workers:
        for r in workers.map(task,range(len(sample))):
            pairs.append(r)
            state('occt',len(pairs))
    pin(OUT/'paired.json',pairs)
    return pairs,fp


def result(pairs,pops):
    rng=np.random.default_rng(42)
    strata={}
    totals=np.zeros((3,len(FIELDS)))
    draws=np.zeros((10000,*totals.shape))
    for label,n in SIZES.items():
        g=[r for r in pairs if r['label']==label]
        assert len(g)==n
        arr=np.array([[[r[k][f] for f in FIELDS] for k in ('original','cut','final')] for r in g],float)
        assert np.isfinite(arr).all() and arr.min()>=0 and arr.max()<=1.000001
        delta=arr[:,2:]-arr[:,:2]
        if label=='cut':assert not delta[:,1].any()
        accepted=np.array([r['approved'] for r in g])
        delta=np.concatenate([delta,(-delta[:,1:])*((~accepted)[:,None,None])],axis=1)
        if label=='fill':assert np.array_equal(arr[:,0],arr[:,1])
        weight=pops[label]/7650
        totals+=weight*delta.mean(0)
        draws+=weight*delta[rng.integers(n,size=(10000,n))].mean(axis=1)
        strata[label]=dict(n=n,population=pops[label],outcomes=dict(Counter(r['status'] for r in g)),
            means={k:dict(zip(FIELDS,arr[:,j].mean(0).tolist())) for j,k in enumerate(('original','cut','final'))},
            norm=[dict(gains=int((d>1.e-6).sum()),losses=int((d< -1.e-6).sum())) for d in delta[:,:,0].T])
    scores={k:{f:dict(delta=float(totals[j,i]),ci95=np.quantile(draws[:,j,i],[.025,.975]).tolist())
               for i,f in enumerate(FIELDS)} for j,k in enumerate(('over_original','over_cut','approval_minus_primary'))}
    timeouts=sum(any(r[k]['timeout'] for k in ('original','cut','final')) for r in pairs)
    a,b=scores['over_original'],scores['over_cut']
    passed=(not timeouts and a[NORM]['delta']>=.010 and min(a[NORM]['ci95'][0],b[NORM]['ci95'][0])>0
            and all(a[k]['delta']>=0 for k in (RAW,SCALE,'valid_single')))
    return dict(strata=strata,weighted=scores,population=7650,unchanged=7650-sum(pops.values()),timeouts=timeouts,passed=bool(passed))


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    state('verify')
    cp.OUT=OUT
    bridge=cp.sandbox()
    assert digest(OUT/'sandbox/cad_worker_a6000.py')==digest(prior_trial.OUT/'sandbox/cad_worker_a6000.py')
    check(bridge)
    grid=np.load(prev.s.NEW,mmap_mode='r',allow_pickle=False)
    selected,pops=sample(grid)
    items,fit,_=population()
    assert np.isin([r['q'] for r in selected],fit).all() and np.isin([r['peers'] for r in selected],fit).all()
    pin(OUT/'protocol.json',dict(source=SOURCE,sample=selected,populations=pops,seed=42,sizes=SIZES,
        scripts={name:digest(Path(name)) for name in ('iter60_merge.py','iter60_trial.py','iter59_combo.py','iter55_cut.py','iter54_repeat.py')},
        scope='Stratified training-only transfer check. Prior 64 excluded. Do not drop any failures. Pair scores on original, accepted cuts and protected fill.',
        policy='Refit peer units and center from candidate mesh and own views only. Execute A union (B intersection C), then accepted cuts. Revert if invalid, >30% total change or addition error >.02 of A mass.',
        gate='Estimate versus original >=.010 Norm, lower95>0 on Norm vs both original and cuts, no Raw, Scale or single drop vs original, no timeouts. Report dual-forecast approval minus primary as a secondary contrast only. Diagnostic only.'))
    prepare(bridge,selected,items,grid)
    pairs,fp=assess(items,selected)
    pin(OUT/'report.json',dict(status='completed',n=len(pairs),scoring=fp,protocol=digest(OUT/'protocol.json'),
        pairs=digest(OUT/'paired.json'),seal=digest(OUT/'sealed.json'),**result(pairs,pops)))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(13)
    for file in ('blind','scores'):(OUT/file).mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                state('completed',sum(SIZES.values()))
            except Exception:
                state('attention_required')
                raise

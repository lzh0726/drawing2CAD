"""Can two fixed occupancy forecasts choose the size correction per training shape?"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter
import fcntl,os
import numpy as np
import torch
from bench_manifest import digest,read
from iter5_interval import shape,iou,sanity
from iter39_align import aligned
from iter66_voted import predictors,predict,check
from iter68_stretch import measure,original
from iter73_physical import phys,s,pin
from iter78_step import inputs,meshes,TRI,N
from iter79_large import SRC,SOURCE,OUT as SPLIT,group,active,paired

OUT=SRC.parent/'adaptive_step'
PLAN='5c562ae7440e2f7437f47bce541c7b53b7d757b55ac96bb742595f4cb4b366d4'
FIELDS=('raw','scaled','shape5','norm7')
SIGNS=[(1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1)]


def choose(scores):
    # scores[n, predictor, step] where steps are zero, half, full.
    gain=(scores-scores[:,:,:1]).min(1)
    return np.where(gain.max(1)>.002,gain.argmax(1),0)


def plans():
    assert digest(SPLIT/'report.json')==PLAN and digest(SPLIT/'plan.json')==read(SPLIT/'report.json')['protocol']
    assert digest(SRC/'report.json')==SOURCE and digest(SRC/'sealed.json')==read(SRC/'report.json')['seal']
    items,rows=inputs()
    base=read(SRC/'sealed.json')['rows']
    assert len(rows)==len(base)==1375
    assert all({k:v[k] for k in r}==r for v,r in zip(base,rows))
    cases=[]
    for row in read(SPLIT/'plan.json')['rows']:
        v=base[row['i']]
        assert not v['cut'] and (v['q'],v['j'])==(row['q'],row['j'])
        assert row['fold']==group(v['j']) and row['use']==active(v)
        if row['use']:cases.append(dict(v,fold=row['fold'],index=row['i']))
    assert Counter(t['fold'] for t in cases)=={0:225,1:231}
    return items,cases


def seal(cases,blobs):
    photo=s.features()
    old=np.load(s.NEW,mmap_mode='r',allow_pickle=False)
    models=predictors()
    check(models)
    def grids(t):
        j=t['j']
        p=original(blobs[j],photo[j,0])
        x=np.array(t['stretch'])
        assert np.array_equal(old[j],measure(p))
        half=measure(p*((1+x)/2))
        full=measure(p*x)
        assert full is not None
        return np.stack([old[j],old[j] if half is None else half,full]),half is None
    rows=[]
    with ThreadPoolExecutor(4) as pool:
        for start in range(0,len(cases),12):
            batch=cases[start:start+12]
            variants,missing=zip(*pool.map(grids,batch))
            grid=np.stack(variants).astype(float)/255.
            preds=predict(models,photo[[t['q'] for t in batch]])
            scores=np.stack([aligned(y,grid) for y in preds],1)
            assert np.isfinite(scores).all() and scores.shape==(len(batch),2,3)
            for t,sel,m,z in zip(batch,choose(scores),missing,scores,strict=True):
                assert not (m and sel==1)
                rows.append(dict(index=t['index'],pick=int(sel),scores=z.tolist(),bad_half=m))
            phys.state('choose',len(rows))
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),rows=rows))


def alignments(a,b):
    # Same principal-axis sign convention as the unmodified OCCT worker.
    return [iou((a[3][0]*v,a[3][1]),b[3],N) for v in SIGNS]


def geometry(t,cache,blobs):
    def vertices(i):
        return np.frombuffer(blobs[i],dtype=TRI,offset=84)['points'].astype(float)
    q=shape(vertices(t['q']))
    src=vertices(t['j'])
    c=(src.max((0,1))+src.min((0,1)))/2
    results=[]
    errors=[]
    for j,v in [(0,None),(4,t['variants'][1]),(2,t['variants'][0])]:
        # Translation leaves inertia unchanged. Use round 78 native mesh before shift.
        trial=shape(src if v is None else (src-c)*v[0]+c)
        raw,translated,scaled=cache['scores'][j]
        principal=alignments(trial,q)
        shape5=max(scaled,max(score for score,_ in principal))
        results.append([raw,scaled,shape5,max(raw,translated,shape5)])
        errors.extend(odd for _,odd in principal)
    return dict(scores=results,odd=max(errors))


def contrast(a,b,groups):
    # Grouped resampling as in round 79, same bootstrap draws for all columns.
    def cols(ix):return list(paired(a[:,ix],b[:,ix],groups).values())
    return dict(zip(FIELDS,cols([0,1,2])+cols([3,1,2])[:1],strict=True))


def report(cases,sel,measured):
    a=np.asarray([m['scores'] for m in measured])
    assert a.shape==(456,3,4) and np.isfinite(a).all() and a.min()>=0 and a.max()<=1.000001
    summaries={}
    for fold,name in enumerate(['explore','replay']):
        ix=np.array([i for i,r in enumerate(cases) if r['fold']==fold])
        picks=sel[ix]
        scores=a[ix]
        groups=[cases[k]['j'] for k in ix]
        base,half,full=scores.transpose(1,0,2)
        selected=scores[np.arange(len(ix)),picks]
        arms=dict(original=base,half=half,full=full,adaptive=selected)
        summaries[name]=dict(n=len(ix),sources=len(set(groups)),chosen=np.bincount(picks,minlength=3).tolist(),
            means={k:dict(zip(FIELDS,v.mean(0).tolist())) for k,v in arms.items()},
            ceiling=dict(zip(FIELDS,(scores.max(1)-full).mean(0).tolist())),
            full_vs_original=contrast(base,full,groups),adaptive_vs_original=contrast(base,selected,groups),
            adaptive_vs_full=contrast(full,selected,groups))
    change=summaries['replay']['adaptive_vs_full']
    good=all(change[f]['ci95'][0]>0 for f in ('shape5','norm7')) and all(change[f]['delta']>=0 for f in ('raw','scaled'))
    return summaries,bool(good and not any(v['odd'] for v in measured))


def run():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    sanity()
    x=np.array([[[.4,.401,.41],[.4,.42,.39]],[[.5,.54,.6],[.5,.55,.51]],[[.7,.72,.77],[.7,.81,.79]]])
    assert choose(x).tolist()==[0,1,2]
    items,cases=plans()
    pin(OUT/'protocol.json',dict(source=PLAN,data=SOURCE,n=456,arms=['original','half','full'],side=N,
        scripts={k:digest(Path(k+'.py')) for k in ('iter84_adaptive','iter5_interval','iter39_align','iter66_voted',
                   'iter68_stretch','iter78_step','iter79_large')},
        scope='Training mesh proxy. Only the 225+231 active cases. Same previous folds. No CAD or validation scores used.',
        policy='Choose the largest worst-of-two aligned occupancy gain above .002 over the original. Otherwise keep original.',
        evaluation='Shape5 = max(scaled, four principal signs). Norm7 adds registered raw and translated. Reference-best by metric is a diagnostic ceiling only.',
        gate='On the 231 replay cases require grouped lower95 above zero vs full for both shape5 and norm7, no raw or scaled decline, no odd intersections.'))
    blobs=dict(meshes(items,sorted({t['j'] for t in cases})))
    if not (OUT/'sealed.json').exists():seal(cases,blobs)
    sealed=read(OUT/'sealed.json')
    assert digest(OUT/'protocol.json')==sealed['protocol']
    assert [v['index'] for v in sealed['rows']]==[t['index'] for t in cases]
    picks=np.array([v['pick'] for v in sealed['rows']])
    assert np.array_equal(picks,choose(np.array([v['scores'] for v in sealed['rows']])))
    # Only after sealing, read the cached mesh comparisons and query meshes.
    phys.state('references')
    assert digest(SRC/'paired.json')==read(SRC/'report.json')['pairs']
    cache=read(SRC/'paired.json')
    blobs.update(meshes(items,sorted({t['q'] for t in cases}-blobs.keys())))
    def one(t):return geometry(t,cache[t['index']],blobs)
    measured=[]
    with ThreadPoolExecutor(4) as pool:
        for row in pool.map(one,cases):
            measured.append(row)
            if len(measured)%10==0:phys.state('measure',len(measured))
    pin(OUT/'paired.json',measured)
    results,passed=report(cases,picks,measured)
    pin(OUT/'report.json',dict(n=456,status='completed',passed=passed,protocol=sealed['protocol'],
        seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json'),odd_cases=sum(m['odd']>0 for m in measured),
        missing_half=sum(v['bad_half'] for v in sealed['rows']),**results))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(15)
    phys.OUT=OUT
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                phys.state('verify')
                run()
                phys.state('completed',456)
            except Exception:
                phys.state('attention_required')
                raise

"""Paired training replay under a preassigned pose, sampling independent of stretch success."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import fcntl,os,random
import torch
import numpy as np
from bench_manifest import read,digest
from iter5_interval import shape,iou,sanity
from iter66_voted import predictors,predict,check
from iter73_physical import VOTE,FIT,OLD,s,phys,setup,SOURCE,pin
from iter77_datum import meshes,geometry,TRI
from iter84_adaptive import N,alignments,FIELDS,contrast
import iter85_axes as axes

OUT=VOTE.parent/'view_consensus'
ARMS=('original','legacy','native','fourfold')


def population():
    assert digest(VOTE/'report.json')==SOURCE
    assert digest(VOTE/'protocol.json')==read(VOTE/'report.json')['protocol']
    assert digest(FIT/'report.json')==read(VOTE/'protocol.json')['source']
    assert digest(VOTE/'blind.json')==read(VOTE/'report.json')['blind']
    assert digest(FIT/'blind.json')==read(FIT/'report.json')['blind']
    items,pairs,_=setup()
    src=read(OLD/'blind.json')['rows']
    assert [(r['q'],r['candidate']) for r in src]==pairs
    no_cut=[i for i,t in enumerate(src) if not t.get('extra')]
    assert len(no_cut)==5232
    randomizer=random.Random(42)
    sample=[dict(index=i,q=pairs[i][0],j=pairs[i][1],k=randomizer.randrange(1,24))
            for i in sorted(randomizer.sample(no_cut,2048))]
    assert len({t['q'] for t in sample})==2048
    return items,sample


def prepare(items,sample,blobs):
    features=s.features()
    grid=np.load(s.NEW,mmap_mode='r',allow_pickle=False)
    models=predictors()
    check(models)
    # Reuse only pre-score actions as a regression test. They never drive the decision.
    fitted=read(FIT/'blind.json')['rows']
    votes=read(VOTE/'blind.json')['plans']
    def one(args):
        t,a,b=args
        j,q,k=t['j'],t['q'],t['k']
        prior=fitted[t['index']]
        assert (prior['q'],prior['candidate'])==(q,j)
        c,d=geometry(blobs[j])
        p=axes.stretch.original(blobs[j],features[j,0])
        if not np.array_equal(axes.stretch.measure(p),grid[j]):
            assert prior['status']=='replay'
            return dict(labels=['replay']*3,edits=[None]*3)
        w=axes.stretch.widths(items[j],features[j,0])
        target=axes.stretch.widths(items[q],features[q,0])
        scales=axes.fit(p,w,target.ravel()[axes.MAP[k]],k)
        res=[axes.proposal(p,grid[j],c,d,x,(a,b)) for x in scales]
        if prior['status']=='used':assert np.allclose(scales[1],prior['stretch'],rtol=0,atol=1.e-9)
        expected=votes.get(str(q),[0,1])[1]==2 and axes.active(dict(variants=[axes.variant(c,d,np.asarray(prior['stretch']),1.)]))
        assert (res[1][1] is not None)==expected
        return dict(labels=[r[0] for r in res],edits=[r[1] for r in res])
    result=[]
    with ThreadPoolExecutor(3) as pool:
        for start in range(0,len(sample),12):
            batch=sample[start:start+12]
            z=predict(models,features[[t['q'] for t in batch]])
            result.extend(pool.map(one,zip(batch,*z,strict=True)))
            phys.state('predict',len(result))
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),rows=result))


def score(t,edit,blobs):
    def points(i):return np.frombuffer(blobs[i],dtype=TRI,offset=84)['points'].astype(float)
    target=shape(points(t['q']))
    src=points(t['j'])
    c,_=geometry(blobs[t['j']])
    seen={}
    odd=0
    def values(dims):
        nonlocal odd
        scale,move=dims if dims is not None else ([1.,1.,1.],[0.,0.,0.])
        key=tuple(np.round(scale,12))
        if key not in seen:
            candidate=shape(src if dims is None else (src-c)*scale+c)
            raw= (candidate[0][0]+move,candidate[0][1])
            scores=[iou(raw,target[0],N),iou(candidate[1],target[1],N),iou(candidate[2],target[2],N),*alignments(candidate,target)]
            odd=max(odd,max(v[1] for v in scores))
            vals=[v[0] for v in scores]
            seen[key]=[vals[0],vals[2],max(vals[2:]),max(vals)]
        return seen[key]
    matrix=[values(x) for x in [None,*edit['edits']]]
    return dict(scores=matrix,odd=odd)


def summarize(sample,rows,measured):
    a=np.zeros((len(sample),4,len(FIELDS)))
    for k,v in measured.items():a[int(k)]=v['scores']
    assert np.isfinite(a).all() and a.min()>=0 and a.max()<=1.000001
    groups=[t['j'] for t in sample]
    statuses={name:dict(Counter(v['labels'][i] for v in rows)) for i,name in enumerate(ARMS[1:])}
    results={ARMS[j]+'_vs_'+ARMS[i]:contrast(a[:,i],a[:,j],groups) for i,j in ((0,1),(0,2),(0,3),(1,2),(2,3))}
    odd=sum(v['odd']>0 for v in measured.values())
    def gate(k):
        r=results[k]
        return not odd and all(r[f]['ci95'][0]>0 for f in ('shape5','norm7')) and all(r[f]['delta']>=0 for f in ('raw','scaled'))
    return dict(n=len(sample),sources=len(set(groups)),odd=odd,scored=len(measured),labels=statuses,
        changed_means={arm:dict(zip(FIELDS,a[[int(k) for k in measured],i].mean(0).tolist())) for i,arm in enumerate(ARMS)},
        paired=results,passed=bool(gate('fourfold_vs_native')),native_gain_confirmed=bool(gate('native_vs_legacy')))


def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    axes.check()
    sanity()
    items,sample=population()
    pin(OUT/'protocol.json',dict(n=2048,source=SOURCE,sample=sample,arms=ARMS,fields=FIELDS,side=N,
        scripts={k:digest(Path(k+'.py')) for k in ('iter85_axes','iter85_transfer','iter83_stability','iter68_stretch','iter84_adaptive','iter5_interval','iter66_voted')},
        scope='Train only. Seed 42 from all 5232 without prior cuts, regardless of fit. One random nonidentity orientation per pair. Hold network predictions and original source frame fixed. No held-out inputs.',
        rule='Change only if both forecasts gain >.002 and some axis varies >10 percent. Fourfold requires three of four leave-one-axis-out folds, then all-camera iterative support fit.',
        gate='Primary fourfold vs native. Secondary native vs legacy. Each requires grouped 95 percent lower bound >0 on shape5 and norm7, no Raw or Scale loss, zero odd rays. No automatic release.',
        denominator='Deltas include unchanged rows as zero. Absolute means only on the union of changes.'))
    phys.state('sources')
    blobs=dict(meshes(items,sorted({t['j'] for t in sample})))
    if not (OUT/'sealed.json').exists():prepare(items,sample,blobs)
    sealed=read(OUT/'sealed.json')
    assert sealed['protocol']==digest(OUT/'protocol.json') and len(sealed['rows'])==len(sample)
    rows=sealed['rows']
    active=[i for i,v in enumerate(rows) if any(v['edits'])]
    phys.state('references',len(active))
    blobs.update(meshes(items,sorted({sample[i]['q'] for i in active}-blobs.keys())))
    def one(k):
        path=OUT/'scores'/f'{k}.json'
        if not path.exists():pin(path,score(sample[k],rows[k],blobs))
        return k,read(path)
    measured={}
    with ThreadPoolExecutor(3) as pool:
        for i,v in pool.map(one,active):
            measured[str(i)]=v
            if len(measured)%10==0:phys.state('proxy',len(measured))
    pin(OUT/'paired.json',measured)
    pin(OUT/'report.json',dict(status='completed',protocol=sealed['protocol'],seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json'),
        **summarize(sample,rows,measured)))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(15)
    phys.OUT=OUT
    (OUT/'scores').mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                phys.state('verify')
                run()
                phys.state('completed',2048)
            except Exception:
                phys.state('attention_required')
                raise

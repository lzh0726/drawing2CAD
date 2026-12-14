"""Training trial 73 replay with protected circular profiles. No queries in evaluation sets."""
import os,fcntl
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from bench_manifest import read,digest,write
from iter2_joint import pin,NORM,FIELDS
from iter68_stretch import original,widths,measure
from iter5_voxel import meshes
from iter66_voted import predictors,predict
from iter71_stretch import s,trio,decide,OLD
from iter73_physical import phys,affine,sample,OUT as LAST,SIZES
from iter74_circles import OUT as SHAPES,ratio,SEAL
from iter75_fit import check,refit

OUT=LAST.parent/'circle_refit'
SOURCE='0cbfb355c21380b283a7e5246592cdf5df584cb4b054e62703707b52c489ef60'


def build(items,tests,features):
    cp=phys.cp
    cp.OUT=OUT
    bridge=cp.sandbox()
    assert digest(OUT/'sandbox/cad_worker_a6000.py')==digest(LAST/'sandbox/cad_worker_a6000.py')
    photos=s.features()
    need={t['peers'][0] for t,v in zip(tests,features,strict=True) if v.get('cyl')}
    data=dict(meshes(items,sorted(need)))
    assert need==data.keys()
    models=predictors()
    grid=np.load(s.NEW,mmap_mode='r',allow_pickle=False)
    rows={r['q']:r for r in read(OLD/'blind.json')['rows']}
    seal=read(LAST/'sealed.json')
    link=digest(OUT/'protocol.json')
    def attempt(t,axes,row):
        q,j=t['q'],t['peers'][0]
        assert rows[q]['candidate']==j
        x=original(data[j],photos[j,0])
        assert np.array_equal(measure(x),grid[j])
        state,z,v=refit(x,widths(items[q],photos[q,0]),widths(items[j],photos[j,0]),axes)
        if state!='fit':return state
        assert all(abs(ratio(z,c['axis'])-1)<1.e-6 for c in axes)
        options=trio(rows[q],grid,[v],{q:0})[None]
        forecasts=predict(models,photos[[q]])
        estimate=np.stack([s.train.agreement(p,options) for p in forecasts],axis=1)
        if decide(estimate)[0,1]!=2:return 'vote'
        g=phys.execute(bridge,row['original'])
        if not g:return 'source'
        d,c=np.array(g['dimensions']),np.array(g['center'])
        text,scale=affine(row['original'],c,d,z)
        h=phys.execute(bridge,text)
        if not h:return 'invalid'
        if abs(h['volume']/(g['volume']*scale.prod())-1)>.02:return 'volume'
        if max(abs(h['dimensions']-d*scale).max(),abs(h['center']-c).max())>.002*d.max():return 'frame'
        row.update(final=text,stretch=z.tolist())
        return 'refit'
    hashes=[]
    for k,(t,v) in enumerate(zip(tests,features,strict=True)):
        assert v['k']==k
        path=LAST/'blind'/f'{k:03d}.json'
        assert digest(path)==seal['rows'][k]
        dst=OUT/'blind'/path.name
        if not dst.exists():
            prev=read(path)
            row=dict(k=k,protocol=link,original=prev['original'],cut=prev['cut'],final=prev['final'],status='retain')
            if v.get('cyl'):
                row['final']=row['cut']
                row['status']=attempt(t,v['cyl'],row)
            pin(dst,row)
        assert read(dst)['protocol']==link
        hashes.append(digest(dst))
        phys.state('blind',len(hashes))
    pin(OUT/'sealed.json',dict(rows=hashes,protocol=link))


def summarize(trial,prior,features,pops):
    values=[]
    for j,(a,b,v) in enumerate(zip(trial,prior,features,strict=True)):
        assert a['original']==b['original'] and a['cut']==b['cut'] and a['label']==b['label']
        cyl=v.get('cyl',[])
        risk=any(c['ratio']>1.02 for c in cyl)
        group=[b['cut'],b['final'],b['cut'] if risk else b['final'],b['cut'] if cyl else b['final'],a['final']]
        values.append([[float(row[f]) for f in FIELDS] for row in group])
    names=['cut','free','reject2','reject_all','refit']
    x=np.array(values)
    assert x.shape==(96,5,len(FIELDS)) and np.isfinite(x).all()
    rng=np.random.default_rng(42)
    means=np.zeros(x.shape[1:])
    boot=np.zeros((10000,*means.shape))
    for key,n in SIZES.items():
        a=x[[r['label']==key for r in trial]]
        assert len(a)==n
        weight=pops[key]/7522
        means+=weight*a.mean(0)
        boot+=weight*a[rng.integers(n,size=(10000,n))].mean(1)
    def delta(i,j):
        return {f:dict(gain=float(means[i,k]-means[j,k]),ci95=np.quantile(boot[:,i,k]-boot[:,j,k],[.025,.975]).tolist())
            for k,f in enumerate(FIELDS)}
    def subset(indices):
        if not indices:return dict(n=0)
        y=x[indices,:,FIELDS.index(NORM)]
        return dict(n=len(indices),means=dict(zip(names,y.mean(0).tolist())),wins_vs_free=int((y[:,4]>y[:,1]+1.e-6).sum()),
            losses_vs_free=int((y[:,4]<y[:,1]-1.e-6).sum()),free_losses_vs_cut=int((y[:,1]<y[:,0]-.10).sum()))
    groups=dict(all=list(range(96)),cyl=[],bores=[],risk=[],thin=[],thick=[],refit=[])
    for k,(v,row) in enumerate(zip(features,trial,strict=True)):
        if not v['accepted']:continue
        groups['thin' if v['thinness']<.1 else 'thick'].append(k)
        if v['cyl']:groups['cyl'].append(k)
        if any(c['inner'] for c in v['cyl']):groups['bores'].append(k)
        if any(c['ratio']>1.02 for c in v['cyl']):groups['risk'].append(k)
        if row['status']=='refit':groups['refit'].append(k)
    summaries={k:subset(v) for k,v in groups.items()}
    changes={names[i]+'_vs_'+names[j]:delta(i,j) for i,j in [(1,0),(2,1),(3,1),(4,1),(4,3),(4,0)]}
    timeouts=sum(any(r[v]['timeout'] for r in (trial[k],prior[k]) for v in ('original','cut','final')) for k in range(len(trial)))
    a=changes['refit_vs_free']
    ok=bool(not timeouts and a[NORM]['ci95'][0]>0 and all(a[k]['gain']>=0 for k in ('valid_single','iou_scale_aligned','iou_raw')))
    return dict(weights=changes,groups=summaries,counts=dict(Counter(r['status'] for r in trial)),passed=ok,timeouts=timeouts)


def run():
    check()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert digest(SHAPES/'report.json')==SOURCE
    f=read(SHAPES/'report.json')
    assert digest(SHAPES/'features.json')==f['features'] and digest(SHAPES/'protocol.json')==f['protocol']
    assert digest(LAST/'sealed.json')==SEAL==read(SHAPES/'protocol.json')['seal']
    items,tests,pops=sample()
    assert tests==read(LAST/'protocol.json')['sample']
    features=read(SHAPES/'features.json')
    pin(OUT/'protocol.json',dict(source=SOURCE,sample=tests,pops=pops,seal=SEAL,
        code={n:digest(Path(n+'.py')) for n in ['iter75_fit','iter75_circles','iter73_physical','iter71_stretch','iter68_stretch']},
        rule='Keep previous results without full cylinders. For aligned complete cylinders constrain equal radial scales. Require both view checks and both material forecasts. Revert to round 54 on all failures.',
        gate='On this training replay require positive lower paired weighted Norm bound vs free fit; nondecreasing Scale, Raw and single, zero timeouts.'))
    if not (OUT/'sealed.json').exists():build(items,tests,features)
    prev=read(LAST/'report.json')
    assert prev['seal']==SEAL and prev['pairs']==digest(LAST/'paired.json') and prev['status']=='completed'
    # Only reuse content-addressed numeric scores, never link to mutable prior results.
    for file in (LAST/'scores').glob('*.json'):
        write(OUT/'scores'/file.name,file.read_bytes(),immutable=True)
    trial,fp=phys.assess(items,tests)
    assert fp==prev['scoring']
    out=summarize(trial,read(LAST/'paired.json'),features,pops)
    assert abs(out['weights']['free_vs_cut'][NORM]['gain']-prev['weighted'][NORM]['delta'])<1.e-10
    pin(OUT/'report.json',dict(status='completed',n=len(tests),protocol=digest(OUT/'protocol.json'),scoring=fp,
         seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json'),prior=digest(LAST/'report.json'),**out))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(13)
    phys.OUT=OUT
    for folder in ('scores','blind'):(OUT/folder).mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                phys.state('verify')
                run()
                phys.state('completed',96)
            except Exception:
                phys.state('attention_required')
                raise

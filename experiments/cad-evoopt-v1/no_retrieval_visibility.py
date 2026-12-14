"""Can an eight-view first-hit oracle detect the excess material? Diagnostic only."""
from concurrent.futures import ThreadPoolExecutor
import base64
import os
from pathlib import Path
import time
import numpy as np
from bench_manifest import MAN, RUN, lines, read, publish, digest
from iter2_joint import pin
from iter5_interval import events
from iter27_planes import SCREEN,D
from no_retrieval_data64 import STEP
from no_retrieval_fit64 import predict
from no_retrieval_mass import overlap
import no_retrieval_field_margin as margin

OUT=RUN/'no_retrieval/dev_visibility_v1'
Q=np.indices((64,64,64),dtype=np.int16)
MID=63


def columns(tri,a,b):
    # All points on a line parallel to (a,b,1) share the same (u,v).
    # In 64-grid units the center rays have integer u and v even for a fractional mesh.
    t=tri.copy()
    t[:,:,0]+=MID+.5-a*t[:,:,2]
    t[:,:,1]+=MID+.5-b*t[:,:,2]
    heads,links,depths=events(t,127)
    idx=np.flatnonzero(heads>=0)
    lo,hi=np.full(len(heads),np.inf),np.full(len(heads),-np.inf)
    j=heads[idx]
    while len(idx):
        z=depths[j]
        lo[idx]=np.minimum(lo[idx],z)
        hi[idx]=np.maximum(hi[idx],z)
        j=links[j]
        good=j>=0
        idx,j=idx[good],j[good]
    return lo,hi


def visibility(t):
    x,y,z=Q
    free=np.zeros(x.shape,np.uint8)
    exterior=np.zeros_like(free)
    for a,b,_ in D[:4]:
        lo,hi=columns(t,a,b)
        idx=(x-32-a*(z-32)+MID)*127+(y-32-b*(z-32)+MID)
        idx=idx.astype(np.int32)
        # Cell center uses 31.5. For a negative sign this shifts by one.
        idx+=(127 if a<0 else 0)+(1 if b<0 else 0)
        assert idx.min()>=0 and idx.max()<127**2
        bot,top=lo[idx],hi[idx]
        outside=~np.isfinite(top)
        exterior+=outside
        free+=((z-31.5>top+.5)|(z-31.5<bot-.5)) & ~outside
    return exterior,free


def box(half):
    v=np.array([[i,j,k] for i in (-1,1) for j in (-1,1) for k in (-1,1)])*np.array(half,float)
    faces=[]
    for axis in (1,2,4):
        for side in (0,axis):
            a,b,c,d=[i for i in range(8) if i&axis==side]
            faces.extend([[a,b,d],[a,c,d]])
    return v[faces]


def unit():
    # Offset rectangular solid: compare exact oblique rays against analytic slab intervals.
    center=np.array([1.19,-3.22,2.67])
    half=np.array([15.14,12.3,6.927])
    solid=box(half)+center
    ext,free=visibility(solid)
    target=np.zeros_like(free)
    misses=np.zeros_like(free)
    for d in D[:4]:
        delta=(center[:,None,None,None]-(Q-31.5))*d[:,None,None,None]
        lo=(delta-half[:,None,None,None]).max(0)
        hi=(delta+half[:,None,None,None]).min(0)
        misses+=hi<lo
        target+=((lo>.5)|(hi<-.5))&(hi>=lo)
    assert np.array_equal(target,free) and np.array_equal(ext,misses)
    shell=np.concatenate([solid,box(half*.5)+center])
    x,f=visibility(shell)
    assert np.array_equal(x,ext) and np.array_equal(f,free)
    assert not (f[33,29,35] or x[33,29,35])


def detail(g,v,ext,free):
    flags=[(ext>0),(ext==0)&(free>=2),(ext==0)&(free==1),(ext==0)&(free==0)]
    assert np.all(sum(flags)==1)
    excess=np.maximum(g-v,0.)
    reductions=[float(excess[m].sum()) for m in flags]
    gains=[]
    actual=overlap(g,v)
    for take in (1,2,3):
        cut=np.logical_or.reduce(flags[:take])
        gains.append(overlap(np.where(cut,0,g),v)-actual)
    return dict(soft=actual,excess=float(excess.sum()/v.sum()),short=float(np.maximum(v-g,0.).sum()/v.sum()),
        shares=(np.array(reductions)/excess.sum().clip(1.e-8)).tolist(),cut_deltas=gains,
        nonvisible_air=float(excess[flags[3]&(v<.02)].sum()/excess.sum().clip(1.e-8)),
        mistakenly_visible_material=float(v[~flags[3]].sum()/v.sum()))


def main():
    unit()
    original=margin.OUT
    data=read(original/'summary.json')
    assert digest(original/'details.json')==data['details']
    old=read(original/'details.json')
    cases=lines(MAN/'image_dev.jsonl')
    assert len(cases)==len(old)==60
    assert all(row['id'][:8]==o['id'] for row,o in zip(cases,old))
    pin(OUT/'protocol.json',dict(source=digest(original/'summary.json'),script=digest(Path(__file__)),n=60,
        rule='Diagnostic reference-only visibility by center-ray on 4 pairs of opposing cameras. Free if ray misses, or first intersection > half the voxel diagonal away. No prediction change.',
        order=['miss_any_line','free_on_two_or_more_lines','free_on_one_line','covered_or_boundary'],
        comparisons=['remove_miss','also_remove_multi','also_remove_single'],scope='Dev only. Not an inference policy or final OCCT metric.'))
    pred,w=predict(cases)
    assert w==read(original/'protocol.json')['weights']
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    assert set(refs)=={r['id'] for r in cases}
    margin.OUT=OUT
    bridge=margin.install()
    def one(j):
        r=old[j]
        if not r['valid_measurement'] or r['err']>4:return dict(id=r['id'],measured=False)
        row=cases[j]
        ref=refs[row['id']]
        path=Path(ref['step_path'])
        assert path.resolve()==Path('/data/lzh/rsi/readonly_eval/splits/dev_steps')/(row['id']+'.step')
        assert digest(path)==ref['step_sha256']
        m=bridge.sandbox_run(dict(step_b64=base64.b64encode(path.read_bytes()).decode()),timeout=150)
        bounds=margin.image(row)[1]
        v,_,_=margin.field(m,bounds)
        t=np.frombuffer(base64.b64decode(m['tri']),'<f4').reshape(-1,3,3).astype(float)
        t-=(t.max((0,1))+t.min((0,1)))/2
        uv=np.einsum('vi,aki->avk',t.reshape(-1,3),SCREEN)
        a=np.stack([uv.min(1),uv.max(1)],1)
        t*=(bounds*a).sum()/np.square(a).sum()/STEP
        obs=detail(pred[j],v,*visibility(t))
        assert abs(obs['soft']-r['truth_vs_field'])<.001
        return dict(id=r['id'],measured=True,norm=r['norm'],shells=r['shells'],**obs)
    with ThreadPoolExecutor(6) as pool:results=list(pool.map(one,range(60)))
    pin(OUT/'cases.json',results)
    good=[r for r in results if r['measured']]
    assert len(good)==59
    low=[r for r in good if r['norm']<.5]
    groups={}
    for tag,part in [('all',good),('low',low),('low_cavity',[r for r in low if r['shells']>1]),
                     ('low_other',[r for r in low if r['shells']==1]),('higher',[r for r in good if r['norm']>=.5])]:
        groups[tag]=dict(n=len(part),**{k:np.mean([r[k] for r in part],axis=0).tolist()
            for k in ('soft','shares','cut_deltas','nonvisible_air','excess','short','mistakenly_visible_material')})
    pin(OUT/'summary.json',dict(n=60,measured=59,groups=groups,cases=digest(OUT/'cases.json'),protocol=digest(OUT/'protocol.json')))


if __name__=='__main__':
    assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
    os.umask(0o077)
    main()

"""Which source of pose dependence changes caliper fits? Training images and neighbor meshes only."""
import fcntl,os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from bench_manifest import read,digest
from iter11_pose import rotation,CAMS
from iter73_physical import setup,phys,pin,s
from iter77_datum import meshes
from iter79_large import SRC,SOURCE,group,active
from iter81_axes import rotated,stretch
from iter82_mine import TRIAL,TRIAL_PROTOCOL

OUT=SRC.parent/'pose_stability'
EX=SRC.parent/'rotated_replay'
EX_HASH='a84a4f529a52043e1a5228ffe7d23bf34e3aca5d4e8fc550a7738bfcb6b63ff7'
MAP=np.array([rotated(np.arange(96).reshape(8,12),k).astype(int) for k in range(24)])
BACK=np.argsort(MAP.reshape(24,96),axis=1).reshape(24,8,12)


def native(jac,observed,source,k):
    t=observed.ravel()[BACK[k]]
    return stretch.fit(jac,t,source)


def verify():
    dirs=np.array(CAMS)
    assert np.array_equal(dirs[0],-dirs[7])
    pairs={tuple(sorted(MAP[k,[0,7],0]//12)) for k in range(24)}
    assert len(pairs)==4 and all(np.array_equal(dirs[a],-dirs[b]) for a,b in pairs)
    for k in range(24):
        assert np.array_equal(MAP[k].ravel()[BACK[k]],np.arange(96).reshape(8,12))
    q=np.array([[0,0,0],[120,0,0],[0,120,0],[0,0,40]],float)
    p=q[[[0,2,1],[0,1,3],[0,3,2],[1,2,3]]]
    a=stretch.spans(p).sum(-1)
    t=stretch.spans(p*[1,.8,1.06]).sum(-1)
    ctrl=probe(p,a,t,stretch.fit(stretch.spans(p),t,a))
    assert ctrl['legacy']['max']>.005 and ctrl['native']['max']<1.e-10
    assert ctrl['split']['max']>0 and ctrl['vertex']['max']>0
    return ctrl


def probe(p,w,t,ref):
    j=stretch.spans(p)
    assert np.allclose(stretch.fit(j,t,w),ref,rtol=0,atol=1.e-9)
    errors={k:[] for k in ['legacy','split','vertex','native']}
    rejected=0
    tie=0
    for k in range(24):
        r=rotation(k)
        perm=np.abs(r)
        wr=w.ravel()[MAP[k]]
        tr=t.ravel()[MAP[k]]
        # Same measurements. Vary held-out view IDs and the support points independently.
        new=stretch.spans(p@r.T)
        mapped=j.reshape(-1,3)[MAP[k]]@perm.T
        back=new.reshape(-1,3)[BACK[k]]@perm
        assert np.allclose(new.sum(-1),mapped.sum(-1),atol=1.e-8,rtol=0)
        tie+=int(abs(new-mapped).max()>1.e-7)
        old=stretch.fit(new,tr,wr)
        split=stretch.fit(mapped,tr,wr)
        vertex=stretch.fit(back,t,w)
        fixed=native(j,tr,w,k)
        assert fixed is not None and np.allclose(fixed,ref,rtol=0,atol=1.e-9)
        if old is None or not stretch.accept(new,stretch.spans((p@r.T)*old),tr,wr):rejected+=1
        for label,x in [('legacy',old),('split',split),('vertex',vertex),('native',fixed)]:
            if x is not None:
                y=perm.T@x if label in ('legacy','split') else x
                errors[label].append(float(abs(y-ref).max()))
    return dict(reject=rejected,jacobian_mismatch=tie,**{k:dict(max=max(v),out=24-len(v),above=sum(t>.01 for t in v)) for k,v in errors.items()})


def inputs():
    assert digest(EX/'report.json')==EX_HASH and digest(TRIAL/'protocol.json')==TRIAL_PROTOCOL
    assert digest(EX/'protocol.json')==read(EX/'report.json')['protocol']
    first=read(TRIAL/'protocol.json')['sample'][read(EX/'protocol.json')['candidate']]
    assert group(first['j'])==1
    assert digest(SRC/'report.json')==SOURCE and digest(SRC/'sealed.json')==read(SRC/'report.json')['seal']
    rows=[v for v in read(SRC/'sealed.json')['rows'] if not v['cut'] and active(v) and not group(v['j'])]
    assert len(rows)==225
    items,pairs,_=setup()
    selected=[first,*rows]
    assert {(v['q'],v['j']) for v in selected}<=set(pairs)
    return items,selected


def run():
    synthetic=verify()
    items,rows=inputs()
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),example=EX_HASH,parent=SOURCE,
        modules={k:digest(Path(k+'.py')) for k in ('iter68_stretch','iter11_pose','iter81_axes','iter79_large')},
        diagnostic='Same round 82 training pair first. Then all 225 active, no-cut exploration pairs. No reference scores or test data.',
        controls='Only split changed, only extremal points recomputed, both changed, neither changed. Maximum absolute axis stretch discrepancy from the native fit.',
        gate='Reproduce known 0.02140 within 0.00001. All 226 x 24 native fits match to 1e-9.'))
    features=s.features()
    blobs=dict(meshes(items,sorted({v['j'] for v in rows})))
    def one(v):
        q,j=v['q'],v['j']
        p=stretch.original(blobs[j],features[j,0])
        w=stretch.widths(items[j],features[j,0])
        t=stretch.widths(items[q],features[q,0])
        return probe(p,w,t,np.asarray(v['stretch']))
    result=[]
    with ThreadPoolExecutor(4) as pool:
        for row in pool.map(one,rows):
            result.append(row)
            if len(result)%5==0:phys.state('poses',len(result))
    pin(OUT/'rows.json',result)
    first=result[0]
    assert abs(first['legacy']['max']-read(EX/'report.json')['maxima']['fit_diff'])<1.e-8
    controls={}
    for m in ['legacy','split','vertex','native']:
        vals=[r[m] for r in result[1:]]
        mx=np.array([r['max'] for r in vals])
        controls[m]=dict(median_max=float(np.median(mx)),p90_max=float(np.quantile(mx,.9)),maximum=float(mx.max()),
            pairs_over_1pct=int((mx>.01).sum()),poses_over_1pct=sum(t['above'] for t in vals),outside=sum(t['out'] for t in vals))
    pin(OUT/'report.json',dict(n=225,status='completed',passed=controls['native']['maximum']<1.e-9,
        protocol=digest(OUT/'protocol.json'),rows=digest(OUT/'rows.json'),example=first,synthetic=synthetic,controls=controls,
        legacy_rejects=sum(r['reject'] for r in result[1:]),pairs_with_rejections=sum(r['reject']>0 for r in result[1:]),
        poses_per_pair=24,pairs_with_jacobian_mismatch=sum(r['jacobian_mismatch']>0 for r in result[1:])))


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
                phys.state('completed',225)
            except Exception:
                phys.state('attention_required')
                raise

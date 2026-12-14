"""Is overfill largely a calibration error? Fit only on excluded auxiliary parts, never on ranking queries."""
from pathlib import Path
import os,fcntl,time
import numpy as np
import torch
from bench_manifest import read,digest,publish
from iter2_joint import pin
from iter14_rank import features,population,summary,BANK,PAIRS
from iter32_net import Network
from iter32_grid import agreement
from iter32_lift import lift
from iter36_confirm import LEARN as F,OUT as D,NEW

OUT=F.parent/'fill_calibration'
SOURCE=F.parent/'material_controls/fill_diagnostic.json'


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def bins(pred):
    return np.rint(pred).clip(0,255).astype(np.uint8)


def table(x,y):
    # Pool adjacent violators on observed bins. Empty bins interpolate.
    idx=bins(x).ravel()
    count=np.bincount(idx,minlength=256)
    mass=np.bincount(idx,weights=y.ravel(),minlength=256)
    blocks=[]
    seen=np.flatnonzero(count)
    for i in seen:
        blocks.append((1,mass[i],count[i]))
        while len(blocks)>1:
            s,a,b=blocks[-2]
            t,c,d=blocks[-1]
            if a*d<=b*c:break
            blocks[-2:]=[(s+t,a+c,b+d)]
    values=np.repeat([a/b for _,a,b in blocks],[n for n,_,_ in blocks])
    return np.interp(np.arange(256),seen,values)


def mass_only(raw,target):
    # Same predicted mass as the calibrated case, distributed by raw weights.
    r=raw.reshape(len(raw),-1).astype(float)
    dst=target.reshape(len(raw),-1).sum(1,dtype=float)
    assert (r.sum(1)>0).all()
    out=r*(dst/r.sum(1))[:,None]
    for j in np.flatnonzero(out.max(1)>255.):
        assert dst[j]<=255*np.count_nonzero(r[j])
        lo,hi=0.,dst[j]/r[j].sum()
        while np.minimum(r[j]*hi,255).sum()<dst[j]:hi*=2
        for _ in range(40):
            mid=.5*(lo+hi)
            if np.minimum(r[j]*mid,255).sum()<dst[j]:lo=mid
            else:hi=mid
        out[j]=np.minimum(r[j]*hi,255)
    assert np.allclose(out.sum(1),dst,rtol=1.e-7,atol=1.e-5)
    return out.reshape(raw.shape)


def check():
    t=table(np.array([0,1,1,2,4]),np.array([0,10,10,4,24]))
    np.testing.assert_allclose(t[:5],[0,8,8,16,24])
    assert np.all(np.diff(t)>=0)
    p=np.array([[255.,1.,2.],[20.,40.,60.]])
    target=np.array([[255.,245.,55.],[10.,20.,30.]])
    np.testing.assert_allclose(mass_only(p,target),[[255.,100.,200.],[10.,20.,30.]])
    assert np.array_equal(table(np.arange(256),np.arange(256)),np.arange(256))


def metrics(pred,y):
    d=pred.astype(float)-y
    total=y.sum((1,2,3))
    return np.stack([agreement(pred,y[:,None])[:,0],d.clip(min=0).sum((1,2,3))/total,
                     (-d).clip(min=0).sum((1,2,3))/total],axis=1)


def group(a,b,c,idx):
    def error(v):
        return dict(excess=float(np.median(v[idx,1])),missing=float(np.median(v[idx,2])))
    pre,post=error(a),error(b)
    return dict(before=pre,after=post,volume_only=error(c),paired=summary(a[idx,0],b[idx,0]),
        over_volume_only=summary(c[idx,0],b[idx,0]),added_missing=post['missing']-pre['missing'])


@torch.inference_mode()
def run():
    check()
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    state('verify')
    reference=read(SOURCE)
    assert reference['fit']==digest(F/'fit.json') and reference['gallery']==digest(BANK/'gallery.json')
    assert read(D/'report.json')['grid']['grid']==digest(NEW)
    fit=read(F/'fit.json')
    assert fit['weights']==digest(F/'network.pt') and fit['split']==digest(F/'split.json')
    assert fit['split']=='3244c2818c01e429c34d1ca72a2b126f2955e6973609d926f5c0a54336aae8ed'
    ids=np.asarray(read(F/'split.json')['check'])
    assert not np.isin(ids,read(F/'split.json')['train']).any()
    assert not np.isin(ids,np.asarray(read(PAIRS/'neighbors.json'))[:,0]).any()
    items,train,_=population()
    assert len(ids)==len(set(ids))==384 and np.isin(ids,train).all()
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),baseline=digest(SOURCE),weights=fit['weights'],
        scope='Reused auxiliary 384 cases only, 6 folds by whole object, seed 42. No changes to ranking protocol.',
        control='Uniform rescaling to same estimated mass, capped at full cell. True CAD is never used to set that mass.',
        gate='Net soft IoU gain >=.02 overall and on low-fill, both lower95>0. Exceed mass-only with lower95>0 overall. Missing median increase <=.10 in both strata. No release.'))
    gallery=read(BANK/'gallery.json')
    sparse=np.array([gallery[items[j]['id']][0]<=.3 for j in ids])
    assert sparse.sum()==112
    weights=torch.load(F/'network.pt',map_location='cpu',weights_only=True)
    net=Network()
    net.load_state_dict(weights)
    net.eval()
    state('infer')
    photos=torch.from_numpy(features()[ids])
    y=np.load(NEW,allow_pickle=False,mmap_mode='r')[ids]
    x=np.concatenate([net(lift(batch)).sigmoid().numpy()*255 for batch in photos.split(12)])
    a=metrics(x,y)
    assert abs(a[:,0].mean()-reference['all']['paired']['new'])<1.e-6
    fold=np.random.default_rng(42).permutation(len(ids))%6
    calibrated=np.full_like(x,np.nan)
    for j in range(6):
        idx=fold==j
        assert idx.sum()==64
        t=table(x[~idx],y[~idx])
        assert np.all(np.diff(t)>=0) and 0<=t[0]<=t[-1]<=255
        calibrated[idx]=t[bins(x[idx])]
    assert np.isfinite(calibrated).all()
    b=metrics(calibrated,y)
    c=metrics(mass_only(x,calibrated),y)
    state('score',384)
    whole=group(a,b,c,np.ones(len(ids),bool))
    low=group(a,b,c,sparse)
    high=group(a,b,c,~sparse)
    ok=(all(q['paired']['delta']>=.02 and q['paired']['ci95'][0]>0 for q in (whole,low))
        and whole['over_volume_only']['ci95'][0]>0 and max(low['added_missing'],high['added_missing'])<=.10)
    pin(OUT/'report.json',dict(protocol=digest(OUT/'protocol.json'),status='completed',passed=bool(ok),
        all=whole,low=low,other=high,fold_sizes=np.bincount(fold).tolist()))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(16)
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as file:
        fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                state('completed',384)
            except Exception:
                state('attention_required')
                raise

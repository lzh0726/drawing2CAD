"""Stratified OCCT changes over all training pairs, including unchanged pairs."""
from collections import Counter
import numpy as np

NORM='iou_paper_normalized'
FIELDS=(NORM,'iou_scale_aligned','iou_raw','iou_translation_aligned','valid_single')
SIZES={'once':1682,'repeat':800}
TOTAL=7714
EPS=1.e-6


def summarize(cases):
    """Estimate paired changes, never absolute full-population scores."""
    if len(cases)!=64:raise ValueError('Expected 64 sampled pairs')
    rng=np.random.default_rng(42)
    strata={}
    draws={}
    means={}
    for label,size in SIZES.items():
        rows=[r for r in cases if r['stratum']==label]
        if len(rows)!=32:raise ValueError('Expected 32 pairs in each stratum')
        idx=rng.integers(32,size=(10000,32))
        weight=size/TOTAL
        group=dict(n=len(rows),population=size,statuses=dict(Counter(r['status'] for r in rows)),
                   timeouts=sum(int(r['timeout']) for r in rows))
        strata[label]=group
        scores={k:np.array([[r[k][f] for f in FIELDS] for r in rows],dtype=float)
                for k in ('before','first','after')}
        if not all(np.isfinite(x).all() and np.all((x>=0)&(x<=1.000001)) for x in scores.values()):
            raise ValueError('Invalid OCCT score')

        def record(contrast,metric,d):
            # The same paired draws are reused for every outcome in this stratum.
            key=(contrast,metric)
            means[key]=means.get(key,0.)+weight*float(d.mean())
            draws[key]=draws.get(key,0.)+weight*d[idx].mean(axis=1)

        for arm in ('before','first'):
            contrast='after_vs_'+arm
            group[contrast]={}
            for j,metric in enumerate(FIELDS):
                old,new=scores[arm][:,j],scores['after'][:,j]
                d=new-old
                record(contrast,metric,d)
                group[contrast][metric]=dict(old=float(old.mean()),new=float(new.mean()),
                    delta=float(d.mean()),gains=int((d>EPS).sum()),losses=int((d< -EPS).sum()),
                    ties=int((abs(d)<=EPS).sum()))

        proxy=np.array([r['proxy_delta'] for r in rows],dtype=float)
        if not np.isfinite(proxy).all():raise ValueError('Invalid grid change')
        norm=scores['after'][:,0]-scores['before'][:,0]
        proxy_sign,norm_sign=[np.where(abs(d)<=EPS,0,np.sign(d)) for d in (proxy,norm)]
        group['proxy']=dict(agree=int((proxy_sign==norm_sign).sum()),
            both_flat=int(((proxy_sign==0)&(norm_sign==0)).sum()),
            opposite=int((proxy_sign*norm_sign<0).sum()),
            proxy_up_norm_down=int(((proxy_sign>0)&(norm_sign<0)).sum()),
            proxy_down_norm_up=int(((proxy_sign<0)&(norm_sign>0)).sum()),
            one_flat=int(((proxy_sign==0)^(norm_sign==0)).sum()))
        for metric,d in [('grid_delta',proxy),('norm_minus_grid',norm-proxy),('mae',abs(norm-proxy))]:
            group['proxy'][metric]=float(d.mean())
            record('proxy',metric,d)

    weighted={}
    for (contrast,metric),delta in means.items():
        weighted.setdefault(contrast,{})[metric]=dict(delta=delta,
            ci95=np.quantile(draws[contrast,metric],[.025,.975]).tolist())
    return dict(n=len(cases),population=TOTAL,unchanged=TOTAL-sum(SIZES.values()),
                seed=42,resamples=10000,epsilon=EPS,strata=strata,weighted=weighted)

"""Score the locked patch experiment on the same train-only holdout as round 19."""
import os
from pathlib import Path
import numpy as np
from iter19_rank import I,OUT as PREV,PAIRS,NFIT,read,digest,pin,summary

OUT=I/'local_patch_train'
METHODS=('kernel','squared','local','shuffled','fused','control')


def load():
    seal=digest(OUT/'sealed.json')
    lock=read(OUT/'sealed.json')
    cfg=read(OUT/'protocol.json')
    assert lock['protocol']==digest(OUT/'protocol.json')
    assert cfg['pairs']==digest(PAIRS/'report.json') and cfg['previous']==digest(PREV/'report.json')
    assert cfg['scripts'] and all(digest(Path(k))==v for k,v in cfg['scripts'].items())
    assert lock['weights'] and all(digest(OUT/k)==v for k,v in lock['weights'].items())
    r=read(PREV/'report.json')
    assert r['seal']==digest(PREV/'sealed.json')
    prev=read(PREV/'sealed.json')
    assert prev['protocol']==r['protocol']==digest(PREV/'protocol.json')
    assert read(PREV/'protocol.json')['pairs']==cfg['pairs']
    assert all(digest(PREV/(k+'.npz'))==v for k,v in prev['weights'].items())
    assert len(lock['queries'])==len(set(lock['queries']))==2000 and lock['queries']==prev['queries']
    choices=lock['choices']
    assert set(choices)==set(METHODS)
    assert all(choices[k]==prev['choices'][k] for k in ('kernel','squared'))
    assert all(len(c)==2000 and all(type(j) is int and 0<=j<3 for j in c) for c in choices.values())

    # Only now may the training-library holdout labels be opened.
    pairs=read(PAIRS/'report.json')
    assert pairs['protocol']==digest(PAIRS/'protocol.json') and pairs['labels']==digest(PAIRS/'labels.json')
    rows=read(PAIRS/'labels.json')[NFIT:]
    assert [r['i'] for r in rows]==lock['queries']
    scores=np.asarray([r['scores'] for r in rows],float)
    assert scores.shape==(2000,3,2) and np.isfinite(scores).all()
    y=scores[:,:,0]
    assert y.min()>=0 and y.max()<=1.000001
    clean=scores[:,:,1].max(1)<=.005*read(PAIRS/'protocol.json')['pose_grid']**2
    assert clean.sum()==1982
    idx=np.arange(len(rows))
    old=np.stack([y[idx,prev['choices'][k]] for k in ('kernel','squared','uniform','weighted')])
    unanimous=np.ptp(old,axis=0)<=1.e-6
    assert unanimous.sum()==1414
    return seal,lock['protocol'],r,y.max(1),{k:y[idx,choices[k]] for k in METHODS},clean,unanimous


def describe(oracle,values,mask):
    top=oracle[mask]
    picked={k:v[mask] for k,v in values.items()}
    stats={}
    for k,x in picked.items():
        regret=top-x
        stats[k]=dict(score=float(x.mean()),exact=int((regret<=1.e-6).sum()),
            loss_gt_0p10=int((regret>.10).sum()),loss_gt_0p30=int((regret>.30).sum()),
            loss=float(regret.sum()),large_loss=float(regret[regret>.30].sum()))
    delta={k:summary(x,picked['fused']) for k,x in picked.items() if k!='fused'}
    return dict(n=len(top),methods=stats,oracle=float(top.mean()),comparisons=delta,
                control_lower_positive=bool(delta['control']['ci95'][0]>0))


def assess():
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    seal,cfg,prev,oracle,values,clean,unanimous=load()
    report=dict(seal=seal,protocol=cfg,metric='Train-only 96 square ray proxy. No OCCT scores.',
        consensus='Old kernel, squared, uniform, weighted scores within 1e-6. Diagnostic only.')
    for name,mask in [('all',np.ones(len(oracle),bool)),('clean',clean)]:
        group=describe(oracle,values,mask)
        delta=group['comparisons']
        for k in ('kernel','squared'):
            assert abs(delta[k]['old']-prev[name]['comparisons'][k]['old'])<1.e-10
        passed=all(delta[k]['delta']>=.005 and delta[k]['ci95'][0]>0 for k in ('kernel','squared'))
        group['passed']=bool(passed and delta['control']['delta']>0)
        report[name]=group
    subset=describe(oracle,values,unanimous)
    subset['contribution_vs_kernel']=float((values['fused']-values['kernel'])[unanimous].sum()/len(oracle))
    report['unanimous']=subset
    report['passed']=report['all']['passed'] and report['clean']['passed']
    assert seal==digest(OUT/'sealed.json') and cfg==digest(OUT/'protocol.json')
    pin(OUT/'report.json',report)
    return report


if __name__=='__main__':
    os.umask(0o077)
    assess()

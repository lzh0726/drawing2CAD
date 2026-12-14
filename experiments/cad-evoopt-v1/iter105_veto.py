"""Post-hoc training-library analysis. Can a conservative veto help the volume search?"""
import os
from pathlib import Path

import numpy as np
from bench_manifest import RUN, digest, read
from iter2_joint import pin
from iter9_selective import summary

SRC=RUN/'iteration2/wide_volume'
OUT=SRC.parent/'volume_veto'
SOURCE='a746e51a3ec924dc63319a3915d208d8b15d772ac0075687cd45aa3788719070'


def folded(x,y,groups):
    unique,inv=np.unique(groups,return_inverse=True)
    fold=np.random.default_rng(42).permutation(len(unique))[inv]%5
    score=np.zeros((len(y),3))
    folds=[]
    for f in range(5):
        test=fold==f
        fit=~test
        assert test.any() and not np.intersect1d(groups[test],groups[fit]).size
        z=(x-x[fit].mean(0))/np.maximum(x[fit].std(0),1e-8)
        target=y[fit]
        noise=np.random.default_rng(42+f).permutation(target)
        for j,(cols,t) in enumerate([(z,target),(z[:,:1],target),(z,noise)]):
            a=cols[fit]
            beta=np.linalg.solve(a.T@a+.1*len(a)*np.eye(a.shape[1]),a.T@(t-t.mean()))
            score[test,j]=t.mean()+cols[test]@beta
        folds.append(int(sum(test)))
    return score,fold,folds


def run():
    assert digest(SRC/'report.json')==SOURCE
    r=read(SRC/'report.json')
    for f,k in [('paired','pairs'),('sealed','seal'),('protocol','protocol')]:
        assert digest(SRC/(f+'.json'))==r[k]
    l=read(SRC/'sealed.json')
    v,s,p,ids,y=map(np.asarray,(l['volume'],l['occupancy'][0],l['choices'],l['ids'],read(SRC/'paired.json')))
    assert y.shape==(1840,4,2) and len(set(l['targets']))==1840 and not np.isin(ids,l['targets']).any()
    z,j,g,_=p.T
    changed=g!=z
    i=np.flatnonzero(changed)
    a,b=z[i],g[i]
    ds=s[i,b]-s[i,a]
    gap=v[i,b]-v[i,a]
    assert len(i)==448 and gap.min()>0 and ds.min()>.002
    base,guard=y[:,0,0],y[:,2,0]
    diff=guard-base
    pin(OUT/'plan.json',dict(source=SOURCE,script=digest(Path(__file__)),folds=5,seed=42,
        kind='Post hoc. Group by new gallery ID. Positive predicted delta only. Ridge .1 after train scaling.',
        reference='Same 1840 as iter104. No validation or official cases. Intervals describe fixed out-of-fold predictions.',
        gate='Delta >=.010 vs top3 and positive vs guard, gap only and permuted in both cohorts.'))
    x=np.column_stack([gap,v[i,a],b+1,ds.min(1),ds.max(1),s[i,a].mean(1),b==j[i]])
    pred,fold,sizes=folded(x,diff[i],ids[i,b])
    assert np.isfinite(pred).all() and sum(sizes)==448
    selections=np.zeros((3,len(y)),bool)
    selections[:,i]=pred.T>0
    policy,gap_only,shuffled=np.where(selections,guard,base)
    pin(OUT/'predictions.json',dict(plan=digest(OUT/'plan.json'),idx=i.tolist(),fold=fold.tolist(),estimates=pred.tolist()))
    def group(t):
        return dict(n=int(sum(t)),net=float(diff[t].sum()),loss=float(diff[t&(diff<0)].sum()),
                    margin=float(ds.min(1)[t[i]].mean()),gap=float(gap[t[i]].mean()))
    def report(m):
        main=summary(base[m],policy[m])
        arms={k:summary(q[m],policy[m]) for k,q in [('guard',guard),('gap_only',gap_only),('shuffled',shuffled)]}
        return dict(main=main,contrasts=arms,passed=main['delta']>=.010 and all(u['delta']>0 for u in arms.values()))
    full=report(np.ones(len(y),bool))
    clean=report(y[:,:,1].max(1)<=.005*96**2)
    pin(OUT/'report.json',dict(status='completed',n=len(y),all=full,clean=clean,
        passed=full['passed'] and clean['passed'],fold_sizes=sizes,
        labels=SOURCE,predictions=digest(OUT/'predictions.json'),plan=digest(OUT/'plan.json'),
        retained=selections.sum(1).tolist(),fold_net=[float((policy-guard)[i[fold==f]].sum()) for f in range(5)],
        subgroups=dict(gain=group(diff>0),loss=group(diff<0),severe=group(diff<-.1),big=group(diff>.1),
                       narrow=group(changed & ((v[np.arange(len(v)),g]-v[np.arange(len(v)),z])<=.02)),
                       wide=group((v[np.arange(len(v)),g]-v[np.arange(len(v)),z])>.02))))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    OUT.mkdir(exist_ok=True)
    run()

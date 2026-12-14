"""Cross-fit a rank-aware material combiner on the 512 training-gallery queries only."""
from pathlib import Path
import os
import numpy as np

from bench_manifest import RUN, digest, read
from iter2_joint import pin
from iter9_selective import summary

ROOT=RUN/'iteration2'
CEIL=ROOT/'volume_ceiling'
SRC=ROOT/'wide_volume'
OUT=ROOT/'soft_volume'
SOURCE='e26ac251d1c41229b474734d36f9f4cddb7ece49886d5be4c65bbdaf2ca1e597'


def features(v,s):
    # The same features and loss are used for narrow and wide training.
    a,b=s.transpose(2,0,1)
    rank=np.broadcast_to(np.log1p(np.arange(v.shape[1])),v.shape)
    x=np.stack([v,(a+b)/2,abs(a-b),rank],axis=2)
    first,second=np.triu_indices(x.shape[2])
    return np.concatenate([x,x[:,:,first]*x[:,:,second]],axis=2)


def fit(x,y,k):
    a=x[:,:k]-x[:,:k].mean(1,keepdims=True)
    a=a.reshape(-1,x.shape[2])
    sd=a.std(0).clip(1e-6)
    a/=sd
    b=(y[:,:k]-y[:,:k].mean(1,keepdims=True)).ravel()
    return np.linalg.solve(a.T@a+.01*len(a)*np.eye(a.shape[1]),a.T@b)/sd


def crossfit(v,s,y,fold):
    n,w=v.shape
    x=features(v,s)
    scores=np.zeros((3,n,w))
    for k in range(5):
        test=fold==k
        train=~test
        assert test.any() and train.any()
        shuffled=y[train][np.random.default_rng(42+k).permutation(train.sum())]
        for t,(width,target) in enumerate([(w,y[train]),(3,y[train]),(w,shuffled)]):
            scores[t,test]=x[test]@fit(x[train],target,width)
    assert np.isfinite(scores).all()
    return scores


def run():
    assert digest(CEIL/'report.json')==SOURCE
    r=read(CEIL/'report.json')
    assert digest(CEIL/'paired.json')==r['pairs'] and digest(CEIL/'protocol.json')==r['protocol']
    cfg=read(CEIL/'protocol.json')
    assert digest(SRC/'report.json')==cfg['source']
    assert digest(SRC/'sealed.json')==read(SRC/'report.json')['seal']
    data=read(SRC/'sealed.json')
    idx=cfg['indices']
    assert len(set(idx))==512 and set(idx).isdisjoint(cfg['reserved'])
    assert np.array_equal(np.array(data['targets'])[idx],cfg['targets'])
    assert np.array_equal(np.array(data['ids'])[idx],cfg['ids'])
    assert len(set(cfg['targets']))==512 and not np.isin(cfg['targets'],cfg['ids']).any()
    v=np.asarray(data['volume'])[idx]
    s=np.asarray(data['occupancy'])[0,idx]
    present=np.array(data['valid'])[idx]
    z,_,guard,_=np.array(cfg['picks']).T
    i=np.arange(len(z))
    eligible=present & present[i,z,None] & (np.arange(24)>=3)
    strict=eligible & ((s-s[i,z,None]).min(-1)>.002) & (v>v[i,z,None])
    for mask in (eligible,strict):mask[i,z]=True
    assert np.array_equal(np.where(strict,v,-np.inf).argmax(1),guard)
    fold=np.random.default_rng(42).permutation(len(z))%5
    pin(OUT/'protocol.json',dict(source=SOURCE,script=digest(Path(__file__)),fold=fold.tolist(),
        summary=digest(Path('iter9_selective.py')),scope='Exploratory train-gallery 512. Each query and its labels held out as a unit.',
        method='Demeaned quadratic ridge .01 on volume, average and disagreement of material, log rank. Max score among incumbent and all valid remote challengers.',
        comparisons=['original triple','hard two-material gate','same ranker inside hard gate','fit first 3 only','permuted training rows'],
        criterion='All and stable: delta at least .010 vs original triple, paired lower 95% positive vs the hard gate, better than other controls. No test release.'))
    pair=np.array(read(CEIL/'paired.json'))
    y=pair[:,:,0]
    assert y.shape==(512,24) and abs(y[i,guard].mean()-r['all']['guard']['new'])<1e-10
    wide,narrow,perm=crossfit(v,s,y,fold)
    def pick(scores,mask=eligible):return np.where(mask,scores,-np.inf).argmax(1)
    ids=dict(base=z,guard=guard,soft=pick(wide),same_gate=pick(wide,strict),narrow=pick(narrow),permuted=pick(perm))
    pin(OUT/'oof.json',dict(protocol=digest(OUT/'protocol.json'),choices={k:t.tolist() for k,t in ids.items()}))
    def measure(rows):
        scores={k:y[i,t][rows] for k,t in ids.items()}
        main=scores.pop('soft')
        contrasts={k:summary(u,main) for k,u in scores.items()}
        take=rows & ~strict[i,ids['soft']]
        delta=y[i,ids['soft']]-y[i,guard]
        return dict(n=len(main),contrasts=contrasts,switches=int(sum(rows&(ids['soft']!=z))),
            outside=int(take.sum()),outside_net=float(sum(delta[take])/len(main)),
            fold_delta=[float(delta[rows&(fold==j)].mean()) for j in range(5)],
            passed=bool(contrasts['base']['delta']>=.010 and contrasts['guard']['ci95'][0]>0 and
                        min(t['delta'] for t in contrasts.values())>0))
    all_rows=measure(np.ones(len(z),bool))
    clean=measure(pair[:,:,1].max(1)<=.005*96**2)
    assert clean['n']==r['clean']['n']
    pin(OUT/'report.json',dict(status='completed',n=len(z),source=SOURCE,protocol=digest(OUT/'protocol.json'),
        predictions=digest(OUT/'oof.json'),all=all_rows,clean=clean,passed=all_rows['passed'] and clean['passed']))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    OUT.mkdir(exist_ok=True)
    run()

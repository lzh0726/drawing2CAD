"""Learn a retrieval score from public train images. The target at inference is eight images only."""
import os
from pathlib import Path
import numpy as np
from bench_manifest import read, digest, publish
from iter5_pairs import OUT as SRC, NFIT, K, features, pin

OUT=SRC.parent/'interval_ranking'


def signals(a,b):
    # a: query renders, b: candidate renders, each (n,3,8*32*32), in original order.
    assert a.shape==b.shape and a.shape[1:]==(3,8192)
    values=[]
    def add(u):
        assert u.ndim==2 and u.shape[1]==8
        values.extend((u.mean(1),u.min(1),u.max(1),u.std(1)))
    def views(x):return x.astype('float32').reshape(-1,3,8,32,32)/255.
    x,y=views(a),views(b)
    base=0.
    for side in (32,16,8):
        if side<32:
            x,y=[q.reshape(len(q),3,8,side,2,side,2).mean((4,6)) for q in (x,y)]
        for k,w in enumerate((.55,.30,.15)):
            u=x[:,k].reshape(len(x),8,-1)
            v=y[:,k].reshape(len(x),8,-1)
            i=(u*v).sum(2)
            d=(u*u+v*v).sum(2)-i
            ma,mb=u.sum(2),v.sum(2)
            jac=i.sum(1)/(d.sum(1)+1.e-8)
            if side==32:base=base+w*jac
            values.append(jac)
            add((i+.001)/(d+.001))
            add(1.-np.abs(u-v).sum(2)/(ma+mb+.01))
            add(np.abs(ma-mb)/(ma+mb+.01))
            if side==32:
                na=x[:,0].sum((2,3))+.01
                nb=y[:,0].sum((2,3))+.01
                add(ma/na)
                add(mb/nb)
                add(np.abs(ma/na-mb/nb))
        overlap=np.minimum(x[:,0],y[:,0])
        weight=overlap.sum((2,3))+.01
        paint=[q[:,1]/np.maximum(q[:,0],.15) for q in (x,y)]
        add((np.abs(paint[0]-paint[1])*overlap).sum((2,3))/weight)
        for level in (.575,.65,.735):
            u,v=[m>level for m in paint]
            add(((u!=v)*overlap).sum((2,3))/weight)
        for axis in (2,3):
            for k in (0,1):
                g,h=[np.diff(q[:,k],axis=axis) for q in (x,y)]
                add(np.abs(g-h).sum((2,3))/(.1+(np.abs(g)+np.abs(h)).sum((2,3))))
    return np.stack(values,1),base


def basis(x,m):
    standardized=np.clip((x-m['mu'])/m['sd'],-4,4)
    return np.concatenate((standardized,np.tanh(standardized@m['W']+m['b'])),axis=-1)


def fit(x,y):
    rng=np.random.default_rng(42)
    d=x.shape[-1]
    m=dict(mu=x.mean((0,1)),sd=x.std((0,1)).clip(1.e-5),avg=y.mean(),
        W=rng.normal(0.,1./np.sqrt(d),(d,768)),b=rng.uniform(-.7,.7,768))
    z=basis(x,m)
    # Within-query differences get extra weight because only relative order matters.
    flat=lambda t:t.reshape(len(y)*K,-1)
    a=flat(z)
    b=flat(z-z.mean(1,keepdims=True))
    u=flat(y-m['avg'])
    v=flat(y-y.mean(1,keepdims=True))
    m['coef']=np.linalg.solve(a.T@a+3*(b.T@b)+30*np.eye(a.shape[1]),a.T@u+3*(b.T@v))
    return m


def predict(x,m):
    return (basis(x,m)@m['coef'])[...,0]+m['avg']


def run():
    report=read(SRC/'report.json')
    for key in ('protocol','neighbors','labels'):
        assert digest(SRC/(key+'.json'))==report[key]
    assert report['fit']>=7500 and report['internal']>=1900
    pairs=np.array(read(SRC/'neighbors.json'))
    labels=read(SRC/'labels.json')
    assert len(pairs)==len(labels)==NFIT+2000 and all(r['i']==i for r,i in zip(labels,pairs[:,0]))
    assert len(set(pairs[:,0]))==len(pairs) and not set(pairs[NFIT:,0]).intersection(pairs[:NFIT].ravel())
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),data=digest(SRC/'report.json'),
        baseline='highest 32x32 Tanimoto 55/30/15 of the three',model='ridge with 768 fixed nonlinear features',
        seed=42,regularizer=30,pair_weight=3,gate='mean gain >=.01 and paired bootstrap lower 95 >0; requires OCCT validation'))
    x=features()
    indices=pairs[:,1:].reshape(-1)
    targets=np.repeat(pairs[:,0],K)
    results=[]
    for off in range(0,len(indices),96):
        sl=slice(off,off+96)
        results.append(signals(x[targets[sl]],x[indices[sl]]))
    feat,score=[np.concatenate(t).astype(float).reshape(len(pairs),K,-1) for t in zip(*results)]
    assert np.isfinite(feat).all() and np.isfinite(score).all()
    # Scores are sorted by the same 32px overlap rule at collection.
    assert float((score.max(1)-score[:,0]).max())<1.e-4
    data=np.array([r['scores'] for r in labels])
    clean=data[:,:,1].max(1)<=.005*read(SRC/'protocol.json')['pose_grid']**2
    train=clean&(np.arange(len(pairs))<NFIT)
    test=clean&~train
    assert int(train.sum())==report['fit'] and int(test.sum())==report['internal']
    m=fit(feat[train],data[train,:,0])
    temp=OUT/'weights.tmp'
    with temp.open('wb') as f:np.savez(f,**m)
    temp.replace(OUT/'weights.npz')
    estimates=predict(feat[test],m)
    assert np.isfinite(estimates).all()
    picks=estimates.argmax(1)
    pin(OUT/'internal_choices.json',dict(query=pairs[test,0].tolist(),positions=picks.tolist(),
         model=digest(OUT/'weights.npz'),protocol=digest(OUT/'protocol.json')))
    y=data[test,:,0]
    old=y[:,0]
    pred=y[np.arange(len(y)),picks]
    delta=pred-old
    draws=np.random.default_rng(42).integers(len(y),size=(10000,len(y)),dtype=np.int32)
    ci=np.quantile(delta[draws].mean(1),[.025,.975])
    publish(OUT/'report.json',dict(metric='training mesh overlap proxy, not OCCT',held_out=len(y),fit=int(train.sum()),
       first=float(old.mean()),prediction=float(pred.mean()),oracle=float(y.max(1).mean()),delta=float(delta.mean()),
       gain=int((delta>1.e-6).sum()),hurt=int((delta< -1.e-6).sum()),switched=int((picks!=0).sum()),
       ci95=ci.tolist(),advance=bool(delta.mean()>=.01 and ci[0]>0),seal=digest(OUT/'internal_choices.json'),
       weights=digest(OUT/'weights.npz'),protocol=digest(OUT/'protocol.json')))


if __name__=='__main__':
    import fcntl
    os.umask(0o077)
    os.nice(10)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').is_file():run()

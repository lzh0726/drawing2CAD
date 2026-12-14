"""Apply the frozen kernel estimate to prior candidates without accessing held-out test cases."""
import os, fcntl
from pathlib import Path
import numpy as np
from bench_manifest import read, digest
from iter2_joint import pin,NORM
import iter14_transfer as transfer
import iter16_kernel as k
from iter14_transfer import fit, prev, I, BANK, SRC, DEV

OUT=I/'kernel_transfer'


def load():
    report=read(k.OUT/'report.json')
    assert report['passed'] and report['protocol']==digest(k.OUT/'protocol.json')
    assert report['ranking']['seal']==digest(k.OUT/'sealed.json')
    assert read(k.OUT/'protocol.json')['script']==digest(Path('iter16_kernel.py'))
    p=read(k.OUT/'predictions.json')
    assert report['predictions']==digest(k.OUT/'predictions.json')
    assert p['kernel']==digest(k.OUT/'kernel.npz')
    with np.load(k.OUT/'kernel.npz',allow_pickle=False) as w:weights=dict(w)
    _,params,model=k.source()
    ids=weights['ids']
    assert len(ids)==9738 and not set(ids).intersection(p['queries'])
    images=fit.features()
    bank=k.design(images[ids],params)
    sample=np.linspace(0,len(p['queries'])-1,64,dtype=int)
    x=k.design(images[np.asarray(p['queries'])[sample]],params)
    assert np.allclose(k.forecast(x,bank,weights),np.asarray(p['new'])[sample],atol=1.e-4)
    return params,model,weights,bank


def select(src,prior,dest,context,control):
    params,model,weights,bank=context
    ids,peers,images=transfer.data(src)
    assert digest(BANK/'retrieved.json')==read(BANK/'report.json')['retrieved']
    geo=read(BANK/'retrieved.json')
    _,median=prev.models()
    g=np.array([[geo[t['id']] or median for t in peers[i]] for i in ids])
    a=np.arange(len(images)).reshape(-1,4)
    vis,agree=fit.rank.extract(images,a)
    x=fit.rank.design(vis,g,agree,'matched')
    z=fit.volume.predict(images,params)
    e=fit.extra_features(images,a,g,z)
    estimate=k.forecast(k.design(images[a[:,0]],params),bank,weights)
    scores=k.apply_candidate(x,g,e,estimate,model)
    if src==SRC:
        assert read(control/'report.json')['seal']==digest(control/'sealed.json')
        ablation=read(control/'sealed.json')
        replay=k.apply_candidate(x,g,e,z[a[:,0]],model)
    assert read(src/'report.json')['seal']==digest(src/'sealed.json')
    assert read(prior/'report.json')['seal']==digest(prior/'sealed.json')
    base=read(prior/'sealed.json')
    hashes={r['id']:r['sha'] for r in read(src/'sealed.json')}
    assert set(ids)==hashes.keys()==base.keys()
    selected={}
    for j,i in enumerate(ids):
        file=src/'blind'/(i+'.json')
        assert digest(file)==hashes[i]
        row=read(file)
        if src==SRC:
            ok=[t for t,r in enumerate(row['candidates']) if r['ok']]
            assert max(ok,key=lambda t:replay[j,t])==ablation[i]['after']
            winner=max(ok,key=lambda t:scores[j,t])
        else:
            ok=['neighbor'+str(t) for t in range(3) if row['visual']['neighbor'+str(t)]['ok']]
            winner=prev.choose(row['three'],ok,scores[j])
        selected[i]=dict(before=base[i]['matched'],after=winner,initial=base[i]['original'])
    pin(dest/'sealed.json',selected)


if __name__=='__main__':
    os.umask(0o077)
    os.nice(13)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prior14=transfer.OUT
        assert read(prior14/'protocol.json')['script']==digest(Path('iter14_transfer.py'))
        context=load()
        pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),fit=digest(k.OUT/'report.json'),
          control=digest(prior14/'mine/report.json'),scoring=digest(Path('iter14_transfer.py')),
          gate=read(prior14/'protocol.json')['gate'],mine=digest(prev.MINE/'report.json'),dev=digest(prev.OUT/'report.json')))
        # Same scoring implementation, writes confined to this process's new folder.
        transfer.OUT=OUT
        for src,prior,name in [(SRC,prev.MINE,'mine'),(DEV,prev.OUT,'dev')]:
            dest=OUT/name
            if not (dest/'sealed.json').exists():select(src,prior,dest,context,prior14/'mine')
            if not (dest/'report.json').exists():transfer.evaluate(src,prior,dest)
            r=read(dest/'report.json')
            assert r['seal']==digest(dest/'sealed.json') and r['protocol']==digest(OUT/'protocol.json')
            print(name,r['passed'],r['changed'],r['metrics'][NORM])
            if not r['passed']:break

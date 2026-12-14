"""Apply a passing material-profile ranker to the locked Dev-Mine and then Dev triples."""
import os,fcntl
from pathlib import Path
import numpy as np
from bench_manifest import digest,read,lines
from iter2_joint import pin,NORM
from iter5_voxel import meshes
import iter14_transfer as transfer
import iter16_transfer as previous
import iter17_rank as fit
from iter17_profiles import profile
from iter14_transfer import I,BANK,SRC,DEV,prev
from iter17_rank import rank,ref

OUT=I/'mass_profile_transfer'


def load():
    report=read(fit.OUT/'report.json')
    assert report['passed'] and report['seal']==digest(fit.OUT/'sealed.json')
    plan=read(fit.OUT/'protocol.json')
    lock=read(fit.OUT/'sealed.json')
    assert lock['protocol']==report['protocol']==digest(fit.OUT/'protocol.json')
    assert all(digest(Path(k))==v for k,v in plan['scripts'].items())
    assert plan['previous']==digest(ref.OUT/'report.json')
    def model(k):
        p=fit.OUT/(k+'.npz')
        assert lock['weights'][k]==digest(p)
        with np.load(p,allow_pickle=False) as db:return dict(db)
    params,_,weights,bank=previous.load()
    net=model('estimator')
    rows=np.searchsorted(weights['ids'],net['ids'])
    assert np.array_equal(weights['ids'][rows],net['ids'])
    return params,weights,bank,net,ref.block(bank,rows),model('profile')


def select(src,prior,dest,context):
    params,weights,bank,net,profilebank,model=context
    ids,peers,images=transfer.data(src)
    parents=lines(transfer.ix.PARENT)
    wanted={p['id'] for i in ids for p in peers[i]}
    assert wanted.isdisjoint(ids)
    keep=[j for j,row in enumerate(parents) if row['id'] in wanted]
    hist={}
    for j,blob in meshes(parents,keep):
        h=profile(blob)
        hist[parents[j]['id']]=h if h is not None else net['avg'].reshape(3,16)
    assert hist.keys()==wanted
    known=np.stack([[hist[t['id']] for t in peers[i]] for i in ids])
    assert digest(BANK/'retrieved.json')==read(BANK/'report.json')['retrieved']
    geo=read(BANK/'retrieved.json')
    old,median=prev.models()
    g=np.array([[geo[t['id']] or median for t in peers[i]] for i in ids])
    a=np.arange(len(images)).reshape(-1,4)
    q=a[:,0]
    vis,agree=rank.extract(images,a)
    x=rank.design(vis,g,agree,'matched')
    replay=rank.base.predict(x,old['matched'])
    query=ref.design(images[q],params)
    mass=fit.normalize(ref.forecast(query,profilebank,net))
    z=np.zeros(len(images))
    z[q]=ref.forecast(query,bank,weights)
    v=np.exp(ref.volume.log_volume(g.reshape(-1,7))).reshape(-1,3)
    weighted=ref.old.augment(x,fit.extra_features(images,a,g,z),'both')
    extra=fit.signals(mass,known,np.exp(z[q]),v)
    pred=rank.base.predict(ref.old.augment(weighted,extra,'both'),model)
    assert np.isfinite(pred).all()
    assert read(src/'report.json')['seal']==digest(src/'sealed.json')
    assert read(prior/'report.json')['seal']==digest(prior/'sealed.json')
    base=read(prior/'sealed.json')
    hashes={r['id']:r['sha'] for r in read(src/'sealed.json')}
    assert set(ids)==hashes.keys()==base.keys()
    chosen={}
    for j,i in enumerate(ids):
        p=src/'blind'/(i+'.json')
        assert digest(p)==hashes[i]
        orig=read(p)
        if src==SRC:
            ok=[k for k,t in enumerate(orig['candidates']) if t['ok']]
            def pick(v):return max(ok,key=lambda k:v[j,k],default=None)
        else:
            ok=['neighbor'+str(k) for k in range(3) if orig['visual']['neighbor'+str(k)]['ok']]
            def pick(v):return prev.choose(orig['three'],ok,v[j])
        assert pick(replay)==base[i]['matched']
        chosen[i]=dict(before=base[i]['matched'],after=pick(pred),initial=base[i]['original'])
    pin(dest/'sealed.json',chosen)


if __name__=='__main__':
    os.umask(0o077)
    os.nice(13)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        context=load()
        pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),fit=digest(fit.OUT/'report.json'),
            scoring=digest(Path('iter14_transfer.py')),mine=digest(prev.MINE/'report.json'),dev=digest(prev.OUT/'report.json'),
            gate=read(transfer.OUT/'protocol.json')['gate']))
        transfer.OUT=OUT
        for src,prior,name in [(SRC,prev.MINE,'mine'),(DEV,prev.OUT,'dev')]:
            dest=OUT/name
            if not (dest/'sealed.json').exists():select(src,prior,dest,context)
            if not (dest/'report.json').exists():transfer.evaluate(src,prior,dest)
            r=read(dest/'report.json')
            assert r['seal']==digest(dest/'sealed.json') and r['protocol']==digest(OUT/'protocol.json')
            print(name,r['n'],r['changed'],r['metrics'][NORM],r['passed'])
            if not r['passed']:break

"""Post-hoc sensitivity of training choices to a volume estimate. No held questions."""
from pathlib import Path
import os,fcntl
import numpy as np
from bench_manifest import read,digest
from iter34_fit import OUT as FIT,inputs,summary,volume,k,BANK,population,pin,NFIT,rank
OUT=FIT.parent/'width_diagnostic'


def run():
    prior=read(FIT/'report.json')
    assert prior['predictions']==digest(FIT/'predictions.json') and not prior['ranking']
    pin(OUT/'protocol.json',dict(parent=digest(FIT/'report.json'),script=digest(Path(__file__)),
        posthoc=True,scope='7985 stable fitting triples. No held-out scores. No model change.',
        arms='Only swap the volume variable, compare actual proxy change. True log volume is a diagnostic, never a deployable rule.'))
    record=read(FIT/'predictions.json')
    _,images,pairs,_,_,g,good,y=inputs()
    assert record['queries']==pairs[:,0].tolist()
    p,g,y=pairs[:NFIT][good],g[:NFIT][good],y[good]
    assert len(p)==7985 and y.shape==(7985,3)
    items,train,held=population()
    assert np.isin(p,train).all() and not np.isin(p,held).any()
    assert digest(BANK/'gallery.json')==read(BANK/'report.json')['gallery']
    labels=read(BANK/'gallery.json')
    z=volume.log_volume(np.array([labels[items[j]['id']] for j in p[:,0]]))
    assert np.isfinite(z).all()
    pred={name:np.asarray(vec[:NFIT])[good] for name,vec in record['values'].items()}
    for name,x in pred.items():assert abs(abs(z-x).mean()-prior['screen']['all'][name])<1.e-7
    pred['known']=z
    v,a=rank.extract(images,p)
    x=rank.design(v,g,a,'matched')
    cues=k.old.extra_features(images,p,g,np.zeros(len(images)))
    _,_,model=k.source()
    idx={name:k.apply_candidate(x,g,cues,estimate,model).argmax(1) for name,estimate in pred.items()}
    r=np.arange(len(y))
    def report(mask):
        t,s=r[mask],idx['old'][mask]
        before=y[t,s]
        values={}
        for name,choice in idx.items():
            after=y[t,choice[mask]]
            values[name]=dict(changed=int((s!=choice[mask]).sum()),metrics=summary(before,after))
        return dict(n=len(t),mean_best=float(y[t].max(1).mean()),trials=values)
    high=np.ptp(g[:,:,0],axis=1)>=.20
    pin(OUT/'report.json',dict(status='completed',posthoc=True,protocol=digest(OUT/'protocol.json'),
         all=report(np.ones(len(y),dtype=bool)),high=report(high),low=report(~high)))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():run()

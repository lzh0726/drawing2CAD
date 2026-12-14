"""Geometry of allowed library candidates, independent of any query label."""
from pathlib import Path
import os, fcntl, time
import numpy as np
from bench_manifest import RUN, SIM, read, digest, publish, lines
from iter2_joint import pin, sha
from iter2_library import ix, training_code
from iter3_fill_train import TRI, AUX
from iter5_voxel import population, meshes

I=RUN/'iteration2'
SRC=I/'spatial_mine200'
DEV=I/'bank80/dev'
OUT=I/'material_stable'
FIELDS=['fill','thin','middle','hydraulic','rms1','rms2','rms3']


def shape(raw):
    if not raw or not 84<len(raw)==84+50*int.from_bytes(raw[80:84],'little'):return None
    p=np.frombuffer(raw,dtype=TRI,offset=84)['points'].astype('float64')
    lo=p.min((0,1))
    dims=p.max((0,1))-lo
    if not np.isfinite(dims).all() or dims.min()<=0:return None
    v=(p-lo-dims*.5)/dims.max()
    d=np.sort(dims/dims.max())
    a,b,c=v.transpose(1,0,2)
    w=np.einsum('ij,ij->i',a,np.cross(b,c))
    volume=abs(w.sum())/6
    fill=volume/d.prod()
    if not 0<fill<=1.0001:return None
    normals=np.cross(b-a,c-a)
    # Bound the absolute change in fill for any origin inside the bounding box.
    worst=np.dot(np.abs(normals.sum(0)),dims/dims.max())/(12*d.prod())
    if worst>=1.e-5:return None
    area=np.linalg.norm(normals,axis=1).sum()/2
    if area<=0:return None
    w=w/w.sum()
    sums=v.sum(1)
    mean=w@sums/4
    cov=(np.einsum('t,tki,tkj->ij',w,v,v)+np.einsum('t,ti,tj->ij',w,sums,sums))/20-np.outer(mean,mean)
    vals=np.linalg.eigvalsh(cov)
    if vals.min()< -1.e-5:return None
    result=np.array([fill,d[0],d[1],2*volume/area/d[0],*np.sqrt(np.clip(vals,0,None)*12)])
    assert np.isfinite(result).all()
    return result.tolist()


def state(phase,**kw):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**kw))


def run():
    items,train,held=population()
    audit=read(SIM/'split_audit.json')
    assert audit['status']=='passed' and not any(audit['intersections'].values())
    known={items[j]['id'] for j in train}
    excluded={items[j]['id'] for j in held}
    parents=lines(ix.PARENT)
    peer_sets=[read(d/'admitted.json')['neighbors'] for d in (DEV,SRC)]
    dev_ids={x['id'] for group in peer_sets for row in group.values() for x in row}
    selected=known|dev_ids
    assert all(selected.isdisjoint(set(g)) for g in peer_sets)
    assert len(known)==17996 and not excluded.intersection(known)
    indices=[j for j,q in enumerate(parents) if q['id'] in selected]
    assert len(indices)==len(selected)
    names=[DEV/'admitted.json',SRC/'admitted.json',I/'fill_candidates/sealed.json']
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),pool=digest(ix.PARENT),fields=FIELDS,
         sources=[digest(f) for f in names],excluded_queries=len(excluded),library=len(known),max_fill_shift=1.e-5,
         criterion='at least 95 percent dev valid replayed neighbor programs within .02 of STL fill and thin ratio',
         diagnostics='low fill <=.30, thin <=.10, low relative 2V/A <=.30, candidate fill spread >=.20, regret >=.10'))
    state('geometry',n=0,total=len(indices))
    results={}
    for i,blob in meshes(parents,indices):
        results[parents[i]['id']]=shape(blob)
        if len(results)%500==0:state('geometry',n=len(results),total=len(indices))
    assert results.keys()==selected
    # Internal withheld IDs can only appear as external candidates, never as fit inputs.
    bank={k:results[k] for k in sorted(known)}
    external={k:results[k] for k in sorted(dev_ids)}
    pin(OUT/'gallery.json',bank)
    pin(OUT/'retrieved.json',external)
    expected=np.load(AUX/'labels.npy',allow_pickle=False)
    previous=read(I/'material_bank/gallery.json')
    unstable=0
    for j in train:
        g=bank[items[j]['id']]
        old=previous[items[j]['id']]
        if old is not None and abs(expected[j]-old[0])>=1.e-5:
            unstable+=1
            assert g is None
        if g is not None:assert abs(expected[j]-g[0])<1.e-5
    assert read(I/'fill_vote/protocol.json')['measurements']==digest(names[2])
    replay=read(names[2])
    errors=[]
    for sid,group in peer_sets[0].items():
        for j,opt in enumerate(group):
            m=replay[sid]['neighbor'+str(j)]
            if not m['ok']:continue
            assert m['sha']==sha(training_code(opt))
            g=external[opt['id']]
            errors.append([abs(m['fill']-g[0]),abs(min(m['dims'])/max(m['dims'])-g[1])] if g else [1.,1.])
    errors=np.array(errors)
    concordance=(errors.max(1)<=.02).mean()
    stats=dict(fit_library=len(bank),external=len(external),prior_unstable=unstable,missing=sum(t is None for t in bank.values()),
        external_missing=sum(t is None for t in external.values()),n=len(errors),within02=int((errors.max(1)<=.02).sum()),
        median_abs=np.median(errors,axis=0).tolist(),p95_abs=np.quantile(errors,.95,axis=0).tolist(),
        passed=bool(len(errors)>=170 and concordance>=.95),gallery=digest(OUT/'gallery.json'),
        retrieved=digest(OUT/'retrieved.json'),protocol=digest(OUT/'protocol.json'))
    publish(OUT/'report.json',stats)
    state('completed')


if __name__=='__main__':
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').is_file():
            try:run()
            except Exception:
                state('attention_required')
                raise

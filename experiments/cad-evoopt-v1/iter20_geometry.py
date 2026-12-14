"""Freeze G for the original candidate triples; recheck eligibility after rendering."""
import fcntl,os,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from bench_manifest import read,lines,digest,publish
from iter2_joint import pin,sha
from iter9_neighbors import models,choose as best,training_code,ix,rank
from iter8_material import shape,meshes
from iter9_selective import CUT
from iter16_transfer import k,fit
from iter20_neighbors import ROOT,DATA,N,PROTOCOL
import iter16_transfer as transfer
import iter3_fill_candidates as fill

OUT=ROOT/'geometry'
ADMITTED=ROOT/'neighbors/original/admitted.json'
KEYS=('neighbor0','neighbor1','neighbor2')


def state(phase,**details):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**details))


def protocol():
    assert digest(ROOT/'protocol.json')==PROTOCOL and CUT==.20 and N==512
    plan=read(ROOT/'protocol.json')
    assert all(digest(Path(f))==v for f,v in plan['implementation'].items())
    assert plan['pool']==digest(ix.PARENT) and plan['index']==digest(ix.ROOT/'index.json')
    report=read(DATA/'report.json')
    assert report['protocol']==PROTOCOL and report['status']=='passed' and not any(report['overlaps'].values())
    assert report['images']==digest(DATA/'images.jsonl') and report['assets']==digest(DATA/'view_hashes.json')
    files=['iter20_geometry','iter20_neighbors','iter2_library','iter2_index','iter3_fill_candidates',
           'iter5_voxel','iter5_rank','iter8_material','iter8_rank','iter9_neighbors','iter9_selective',
           'iter14_rank','iter14_hull','iter14_volume','iter16_kernel','iter16_transfer']
    return dict(policy=PROTOCOL,rule=plan['rule'],data=digest(DATA/'report.json'),admitted=digest(ADMITTED),
        scripts={s:digest(Path(s+'.py')) for s in files},threshold=CUT,
        weights=[digest(p) for p in (rank.OUT/'matched.npz',fit.OUT/'both.npz',
                 fit.OUT/'estimator.npz',k.OUT/'kernel.npz')],
        occt=[digest(fill.p1.LEGACY/f) for f in ('cad_worker_a6000.py','cad_worker_bridge.py')])


def proposal(order,valid):
    # Restricting to rendered candidates can only reduce the measured range.
    keys=[t for t in KEYS if t in valid]
    if len(keys)<2 or float(np.ptp([order['fill'][t] for t in keys]))<CUT:return None
    a,b=[best(keys[0],keys,order[s]) for s in ('matched','kernel')]
    return a if a==b else None


def choose(order,winner,old_visual):
    if not winner.startswith('neighbor'):return winner
    assert order['hashes']=={t:old_visual[t]['sha'] for t in KEYS}
    valid=[t for t in KEYS if old_visual[t]['ok']]
    assert winner in valid and all(t in order['valid'] for t in valid)
    return proposal(order,valid) or winner


def measure(peer):
    jobs={}
    orders={}
    for i,group in peer.items():
        assert len(group)==3
        hashes={}
        for t,q in zip(KEYS,group):
            code=training_code(q)
            hashes[t]=sha(code)
            jobs[hashes[t]]=code
        orders[i]=dict(hashes=hashes)
    material={}
    for folder in ('measure','retry'):
        fill.OUT=OUT/folder
        todo=[(h,code) for h,code in jobs.items() if h not in material]
        if not todo:break
        state(folder,n=0,total=len(todo))
        with ThreadPoolExecutor(max_workers=4 if folder=='measure' else 1) as ex:
            for n,((h,_),m) in enumerate(zip(todo,ex.map(fill.measure,todo)),1):
                assert m['sha']==h
                if m['ok']:
                    assert np.isfinite(m['fill']) and m['fill']>0
                    material[h]=m['fill']
                if n%32==0:state(folder,n=n,total=len(todo))
    for row in orders.values():
        valid={t:h for t,h in row['hashes'].items() if h in material}
        v={t:material[h] for t,h in valid.items()}
        row.update(valid=valid,fill=v,high=len(v)>1 and float(np.ptp(list(v.values())))>=CUT,
                   matched=None,kernel=None,choice=None)
    return orders,len(jobs)-len(material)


def rank_high(images,parents,peer,orders):
    ids=sorted(i for i,r in orders.items() if r['high'])
    if not ids:return
    state('features',n=len(ids))
    wanted={t['id']:t['key'] for i in ids for t in peer[i]}
    photos={r['id']:ix.query(r) for r in images}
    assert not set(wanted.values()).intersection(v[1] for v in photos.values())
    take=[j for j,x in enumerate(parents) if x['id'] in wanted]
    g={parents[j]['id']:shape(blob) for j,blob in meshes(parents,take)}
    features={}
    for part in read(ix.ROOT/'index.json'):
        f=ix.path(part['shard'])
        assert digest(f)==part['sha']
        with np.load(f,allow_pickle=False) as db:
            keep=[(j,s) for j,s in enumerate(db['ids'].tolist()) if s in wanted]
            if not keep:continue
            desc,keys=db['desc'],db['keys']
            for j,s in keep:
                assert wanted[s]==keys[j]
                features[s]=desc[j].copy()
    assert features.keys()==g.keys()==wanted.keys()
    state('ranking',n=len(ids))
    # Same training-only inference as iter18_val.consensus, without an incumbent.
    matched,median=models()
    params,model,weights,bank=transfer.load()
    inputs=np.stack([[photos[i][0],*[features[t['id']] for t in peer[i]]] for i in ids]).reshape(-1,3,8192)
    a=np.arange(len(inputs)).reshape(-1,4)
    vis,agree=rank.extract(inputs,a)
    geo=np.array([[g[t['id']] or median for t in peer[i]] for i in ids])
    x=rank.design(vis,geo,agree,'matched')
    scores=rank.base.predict(x,matched['matched'])
    z=np.zeros(len(inputs))
    z[a[:,0]]=k.forecast(k.design(inputs[a[:,0]],params),bank,weights)
    cues=fit.extra_features(inputs,a,geo,z)
    other=rank.base.predict(fit.augment(x,cues,'both'),model)
    assert scores.shape==other.shape==(len(ids),3) and np.isfinite([scores,other]).all()
    for j,i in enumerate(ids):
        o=orders[i]
        o.update(matched=scores[j].tolist(),kernel=other[j].tolist())
        o['choice']=proposal(o,o['valid'])


def load():
    report=read(OUT/'report.json')
    assert report['status']=='completed' and report['seal']==digest(OUT/'sealed.json')
    seal=read(OUT/'sealed.json')
    assert seal['protocol']==report['protocol']==digest(OUT/'protocol.json') and read(OUT/'protocol.json')==protocol()
    orders=seal['orders']
    assert len(orders)==report['n']==N and orders.keys()==read(ADMITTED)['neighbors'].keys()
    assert all(o['choice']==proposal(o,o['valid']) for o in orders.values())
    return orders


def run():
    state('checking')
    pin(OUT/'protocol.json',protocol())
    images=lines(DATA/'images.jsonl')
    hashes=read(DATA/'view_hashes.json')
    peer=read(ADMITTED)['neighbors']
    assert N==len(images)==len(peer) and peer.keys()==hashes.keys()=={r['id'] for r in images}
    for r in images:
        assert set(r)=={'images','id'} and len(r['images'])==8
        assert hashes[r['id']]==[digest(Path(p)) for p in r['images']]
    parents=lines(ix.PARENT)
    train={r['id'] for r in parents}
    assert train.isdisjoint(peer) and all(q['id'] in train for group in peer.values() for q in group)
    orders,missing=measure(peer)
    rank_high(images,parents,peer,orders)
    assert read(OUT/'protocol.json')==protocol()
    lock=digest(OUT/'protocol.json')
    pin(OUT/'sealed.json',dict(protocol=lock,orders=orders))
    pin(OUT/'report.json',dict(status='completed',protocol=lock,seal=digest(OUT/'sealed.json'),n=N,
        high=sum(o['high'] for o in orders.values()),unmeasured_programs=missing,
        proposals=sum(o['choice'] is not None for o in orders.values())))


if __name__=='__main__':
    os.umask(0o077)
    os.nice(13)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if not (OUT/'report.json').exists():run()
            load()
            state('completed',n=N)
        except Exception:
            state('attention_required')
            raise

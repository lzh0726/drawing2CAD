"""Dev only. Freeze model vs bank choice, then change the order of the same retrieved triple."""
from pathlib import Path
import os
import numpy as np
from bench_manifest import MAN, lines, read, digest
from iter2_joint import FIELDS, NORM, BASE, pin, sha
from iter8_material import ix, DEV, I, training_code
from iter8_mine import OUT as MINE, rank, BANK

OUT=I/'rank_geometry_neighbors_dev'


def models():
    assert read(MINE/'report.json')['passed']
    assert read(MINE/'protocol.json')['model']==digest(rank.OUT/'report.json')
    assert read(rank.OUT/'report.json')['seal']==digest(rank.OUT/'sealed.json')
    fit=read(rank.OUT/'sealed.json')
    assert digest(rank.OUT/'protocol.json')==fit['protocol']
    assert all(digest(Path(k))==v for k,v in read(rank.OUT/'protocol.json')['scripts'].items())
    db={}
    for mode,h in fit['weights'].items():
        path=rank.OUT/(mode+'.npz')
        assert digest(path)==h
        with np.load(path,allow_pickle=False) as f:db[mode]=dict(f)
    return db,fit['median']


def scores(x,g,a,db):
    return {name:rank.base.predict(rank.design(x,g,a,name),model) for name,model in db.items()}


def choose(winner,available,values):
    if not winner.startswith('neighbor'):return winner
    assert winner in available
    return max(available,key=lambda k:values[int(k[len('neighbor'):])])


def select():
    model,median=models()
    assert read(BANK/'protocol.json')['sources'][0]==digest(DEV/'admitted.json')
    assert digest(BANK/'retrieved.json')==read(BANK/'report.json')['retrieved']
    assert digest(DEV/'sealed.json')==read(DEV/'report.json')['seal']
    path=MAN/'image_dev.jsonl'
    assert read(I/'render_dev/protocol.json')['queries']==digest(path)
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),fit=digest(rank.OUT/'sealed.json'),
        blind=digest(DEV/'sealed.json'),neighbors=digest(DEV/'admitted.json'),photos=digest(path),
        gate='positive lower95; gain >=.01 over current, above vision and shuffled; no validity loss or timeout',
        policy='native archive descriptors only. Retain original generation decision. Order only executed neighbors.'))
    photos={v['id']:ix.query(v) for v in lines(path)}
    peers=read(DEV/'admitted.json')['neighbors']
    ids=sorted(photos)
    assert len(ids)==60 and set(ids)==set(peers)
    want={r['id']:r['key'] for a in peers.values() for r in a}
    assert not set(want).intersection(ids)
    assets={}
    for part in read(ix.ROOT/'index.json'):
        p=ix.path(part['shard'])
        assert digest(p)==part['sha']
        with np.load(p,allow_pickle=False) as data:
            keep=[(j,i) for j,i in enumerate(data['ids'].tolist()) if i in want]
            if not keep:continue
            desc,keys=data['desc'],data['keys']
            for j,i in keep:
                assert want[i]==keys[j]
                assets[i]=desc[j].copy()
    assert assets.keys()==want.keys()
    geo=read(BANK/'retrieved.json')
    imgs=np.stack([np.stack([photos[i][0],*[assets[t['id']] for t in peers[i]]]) for i in ids])
    features,agree=rank.extract(imgs.reshape(-1,3,8192),np.arange(240).reshape(60,4))
    g=np.array([[geo[t['id']] or median for t in peers[i]] for i in ids])
    preds=scores(features,g,agree,model)
    assert all(np.isfinite(v).all() for v in preds.values())
    expected={e['id']:e['sha'] for e in read(DEV/'sealed.json')}
    assert expected.keys()==photos.keys()
    picked={}
    for idx,i in enumerate(ids):
        f=DEV/'blind'/(i+'.json')
        assert digest(f)==expected[i]
        u=read(f)
        before=u['three']
        valid=[]
        for j,entry in enumerate(peers[i]):
            key='neighbor'+str(j)
            assert entry['key']!=photos[i][1] and sha(training_code(entry))==u['visual'][key]['sha']
            if u['visual'][key]['ok']:valid.append(key)
        picked[i]=dict(original=before,**{k:choose(before,valid,s[idx]) for k,s in preds.items()})
    assert sum(v['original'].startswith('neighbor') for v in picked.values())==43
    pin(OUT/'sealed.json',picked)


def evaluate(out):
    assert read(out/'protocol.json')['blind']==digest(DEV/'sealed.json')
    audit=read(I/'dev8_prior_audit/report.json')
    assert audit['timeouts']==0 and digest(DEV/'paired.json')==audit['paired']
    assert audit['scorer']==read(BASE/'metrics/C.json')['scoring_implementation']
    choices=read(out/'sealed.json')
    units=sorted(read(DEV/'paired.json'),key=lambda r:r['id'])
    assert len(units)==len(choices)==60
    assert all(choices[r['id']]['original']==r['arm'] for r in units)
    draws=np.random.default_rng(42).integers(60,size=(10000,60))
    data={k:np.array([[r['metrics'][choices[r['id']][k]][f] for f in FIELDS] for r in units],dtype=float)
          for k in ('original',*rank.MODES)}
    methods={}
    for k,vals in data.items():
        d=vals[:,list(FIELDS).index(NORM)]-data['original'][:,list(FIELDS).index(NORM)]
        methods[k]=dict(mean=dict(zip(FIELDS,vals.mean(0).tolist())),delta=float(d.mean()),
             gain=int(sum(d>1.e-6)),hurt=int(sum(d< -1.e-6)),severe=int(sum(d<-.3)),
             changes=sum(r[k]!=r['original'] for r in choices.values()),
             ci95=np.quantile(d[draws].mean(1),[.025,.975]).tolist())
    base=methods['original']['mean']
    assert all(abs(base[k]-read(DEV/'report.json')['methods']['three']['mean'][k])<1.e-9 for k in FIELDS)
    m=methods['matched']
    passed=(m['delta']>=.01 and m['ci95'][0]>0 and m['mean']['valid_single']>=base['valid_single']
        and m['delta']>max(methods['vision']['delta'],methods['shuffled']['delta']))
    pin(out/'report.json',dict(n=60,methods=methods,passed=passed,scorer=audit['scorer'],timeouts=0,
           protocol=digest(out/'protocol.json'),seal=digest(out/'sealed.json'),pairs=audit['paired']))


if __name__=='__main__':
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(parents=True,exist_ok=True)
    select()
    evaluate(OUT)

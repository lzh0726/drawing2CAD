"""Compare field-derived programs on the same image. Score only after all three selections are sealed."""
import os
import sys
import numpy as np
from pathlib import Path
from bench_manifest import RUN,read,digest
from iter2_joint import pin,NORM,RAW,FIELDS,sha

HOME=RUN/'no_retrieval'
SOURCES={'p32':HOME/'dev_programs32_v1','p64':HOME/'dev_programs64_v1','extra':HOME/'dev_complex64_v1'}
OUT=HOME/'dev_proposals_union_v1'


def choose(objs):
    # Only compare occupancy gains relative to the incumbent, within one resolution.
    opts=[]
    arms={'baseline':['p32','anchored']}
    ref=objs['p32']['pool']['anchored']
    for tag,data in objs.items():
        pool=data['pool']
        old=pool['anchored']
        assert ref['sha']==old['sha'] and abs(old['score']-ref['score'])<1e-7
        arms[tag]=[tag,data['arms']['guarded']]
        for k,m in pool.items():
            if k in ['C','anchored'] or m['material'] is None or old['material'] is None:continue
            v=m['score']-old['score']
            s=m['reg']-old['reg']
            d=m['material']-old['material']
            if s>-.020 and v>-.025 and d>.025 and v+.3*d>.018:
                opts.append((tag,k,v+.30*d,v))
    for name,tags in (('high',['p64','extra']),('single_double',['p32','p64']),('union',list(objs)),('visible',list(objs))):
        choices=[q for q in opts if q[0] in tags]
        if choices:
            win=max(choices,key=lambda q:q[3] if name=='visible' else q[2])
            arms[name]=list(win[:2])
        else:arms[name]=arms['baseline']
    return arms


def predict():
    rows={}
    for tag,p in SOURCES.items():
        sign=read(p/'sealed.json')
        assert sign['protocol']==digest(p/'protocol.json') and read(p/'protocol.json')['retrieval'] is False
        if rows:assert set(rows)==set(sign['rows'])
        for i,h in sign['rows'].items():
            f=p/'blind'/(i+'.json')
            assert digest(f)==h
            obj=read(f)
            assert obj['id']==i and obj['protocol']==sign['protocol']
            assert all(sha(m['code'])==m['sha'] for m in obj['pool'].values())
            rows.setdefault(i,{})[tag]=obj
    assert len(rows)==60
    decisions={i:choose(r) for i,r in rows.items()}
    pin(OUT/'sealed.json',dict(n=60,script=digest(Path(__file__)),parents={k:digest(p/'sealed.json') for k,p in SOURCES.items()},
        primary='union vs p32. Delta >=.01, Raw >= prior, no timeout or invalid, high hurt <= 1. External blind evaluation required.',
        selection='Only per-image paired gains with original VISTA and predicted material thresholds. No references or caches from unrelated cases.',
        rows=decisions))


def score():
    lock=read(OUT/'sealed.json')
    rows=lock['rows']
    assert lock['script']==digest(Path(__file__)) and len(rows)==60
    metrics={}
    sig=set()
    for tag,p in SOURCES.items():
        summary=read(p/'summary.json')
        assert digest(p/'paired.json')==summary['results_sha256'] and lock['parents'][tag]==summary['seal']==digest(p/'sealed.json')
        sig.add(summary['scoring'])
        metrics[tag]=read(p/'paired.json')
        assert set(metrics[tag])==set(rows)
    assert len(sig)==1
    def measure(i,a):
        t,k=rows[i][a]
        return metrics[t][i][k]
    ids=sorted(rows)
    def values(a,k):return np.array([measure(i,a)[k] for i in ids],float)
    b=values('p32',NORM)
    boot=np.random.default_rng(42).integers(60,size=(10000,60))
    def cmp(x,base):
        d=x-base
        return dict(delta=float(d.mean()),ci95=np.quantile(d[boot].mean(1),[.025,.975]).tolist(),
                    wins=int((d>1e-6).sum()),losses=int((d< -1e-6).sum()),hurt=int(((base>=.78)&(d<-.08)).sum()))
    table={}
    for a in rows[ids[0]]:
        x=values(a,NORM)
        table[a]=dict(**{k:float(values(a,k).mean()) for k in FIELDS},timeouts=int(values(a,'timeout').sum()),
                      ge70=int((x>=.70).sum()),vs_first=cmp(x,b),vs_original=cmp(x,values('baseline',NORM)))
    oracle=[max(t[i][k][NORM] for t in metrics.values() for k in t[i] if k!='C') for i in ids]
    a=table['union']
    d=a['vs_first']
    passed=d['delta']>=.01 and a[RAW]>=table['p32'][RAW] and not a['timeouts'] and a['valid_single']==1 and d['hurt']<=1
    cases=[dict(id=i[:8],choices=rows[i],norm={arm:measure(i,arm)[NORM] for arm in table},oracle=oracle[j]) for j,i in enumerate(ids)]
    pin(OUT/'details.json',cases)
    pin(OUT/'summary.json',dict(n=60,passed=passed,oracle=float(np.mean(oracle)),arms=table,seal=digest(OUT/'sealed.json'),
        scores={k:digest(p/'paired.json') for k,p in SOURCES.items()},details=digest(OUT/'details.json')))


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['predict'],['score'])
    os.umask(0o077)
    if sys.argv[1]=='predict':predict()
    else:score()

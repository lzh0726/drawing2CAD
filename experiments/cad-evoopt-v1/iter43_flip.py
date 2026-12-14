"""Read-only selection audit on the 2,000 held training triples. No geometry inference."""
import json,os
from pathlib import Path
import numpy as np
from bench_manifest import RUN,SIM,read,lines,digest,write

I=RUN/'iteration2'
F=I/'learned_material_v2'
C=I/'calibrated_rank'
P=I/'interval_pairs'
B=I/'material_stable'
POOL=SIM/'retrieval/pool20k.jsonl'
OUT=I/'calibration_flips'
EPS=1.e-6
ARMS=(('kernel','original'),('kernel','ordered'),('original','ordered'))


def inputs():
    old,cur=[read(d/'report.json') for d in (F,C)]
    a,b=[read(d/'sealed.json') for d in (F,C)]
    f,c=[read(d/'protocol.json') for d in (F,C)]
    assert old['status']==cur['status']=='completed'
    assert old['ranking']['seal']==digest(F/'sealed.json') and cur['seal']==digest(C/'sealed.json')
    assert old['protocol']==a['protocol']==digest(F/'protocol.json')
    assert cur['protocol']==b['protocol']==digest(C/'protocol.json')
    assert c['script']==digest(Path('iter42_rank.py')) and c['source']==digest(F/'report.json')
    assert c['calibration']==digest(I/'half_calibration/report.json')
    assert all(digest(Path(k))==v for k,v in f['files'].items())
    assert old['fit']['weights']==a['weights'] and a['weight']==old['ranking']['weight']
    assert abs(a['weight']-b['original_weight'])<1.e-7 and b['weight']==cur['weight']
    assert a['coverage']==b['coverage']==cur['coverage']
    assert a['choices']['kernel']==b['choices']['kernel'] and a['choices']['ordered']==b['choices']['original']
    assert old['ranking']['all']['ordered']==cur['all']['original']
    assert digest(P/'report.json')==f['pairs']
    pr=read(P/'report.json')
    assert all(digest(P/(k+'.json'))==pr[k] for k in ('labels','neighbors','protocol'))
    cfg=read(P/'protocol.json')
    assert cfg['k']==3 and digest(POOL)==cfg['source']
    n=cfg['fit']
    rows=read(P/'labels.json')[n:]
    triples=np.asarray(read(P/'neighbors.json')[n:])
    assert triples.shape==(2000,4) and c['queries']==len(rows)==2000
    assert triples[:,0].tolist()==a['queries']==b['queries']==[r['i'] for r in rows]
    assert len(set(a['queries']))==2000 and not np.isin(triples[:,1:],triples[:,0]).any()
    labels=np.asarray([r['scores'] for r in rows])
    assert labels.shape==(2000,3,2) and np.isfinite(labels).all()
    assert (labels[:,:,1].max(1)<=.005*cfg['pose_grid']**2).sum()==c['stable']==1982
    y=labels[:,:,0]
    picks={k:np.asarray(b['choices'][k]) for k in ('kernel','original','ordered')}
    assert all(v.shape==(2000,) and v.dtype.kind=='i' and v.min()>=0 and v.max()<3 for v in picks.values())
    # Pool positions, never query shapes, join the three candidates to the frozen gallery.
    ids=[r['id'] for r in lines(POOL)]
    assert len(ids)==len(set(ids))==20000 and triples.min()>=0 and triples.max()<len(ids)
    assert digest(B/'report.json')==read(I/'rank_geometry_stable/protocol.json')['bank']
    assert digest(B/'gallery.json')==read(B/'report.json')['gallery']
    assert read(B/'protocol.json')['fields'][0]=='fill'
    gallery=read(B/'gallery.json')
    assert not set(gallery).intersection(ids[j] for j in triples[:,0])
    def fraction(j):
        v=gallery[ids[j]]
        if v is None:return np.nan
        assert 0<v[0]<=1.0001
        return v[0]
    fill=np.array([[fraction(j) for j in t] for t in triples[:,1:]])
    return y,picks,fill,cur


def compare(y,before,after,fill):
    idx=np.arange(len(y))
    a,b=y[idx,before],y[idx,after]
    d=b-a
    shift=fill[idx,after]-fill[idx,before]
    def direction(mask):
        values=shift[mask]
        def stat(m):return dict(n=int(m.sum()),sum=float(d[mask][m].sum()))
        return dict(denser=stat(values>EPS),sparser=stat(values< -EPS),
                    equal=stat(abs(values)<=EPS),missing=stat(~np.isfinite(values)))
    up,down=d>EPS,d< -EPS
    switch=before!=after
    gap=y.max(1)-b
    return dict(changed=int(switch.sum()),gains=int(up.sum()),losses=int(down.sum()),
        ties=int((switch&~up&~down).sum()),loss_gt_010=int((d<-.10).sum()),
        gain_sum=float(d[up].sum()),loss_sum=float(d[down].sum()),net_sum=float(d.sum()),
        old=float(a.mean()),new=float(b.mean()),delta=float(d.mean()),
        residual_cases=int((gap>EPS).sum()),regret_sum=float(gap.sum()),regret_mean=float(gap.mean()),
        gain_direction=direction(up),loss_direction=direction(down))


def breakdown(y,picks,fill):
    complete=np.isfinite(fill).all(1)
    spread=np.ptp(fill,axis=1)
    result={}
    for group,mask in (('all',np.ones(len(y),bool)),('spread_ge_020',complete&(spread>=.20)),
                       ('spread_lt_020',complete&(spread<.20)),('missing',~complete)):
        r=result[group]=dict(n=int(mask.sum()))
        if not mask.any():continue
        r['oracle']=float(y[mask].max(1).mean())
        for a,b in ARMS:
            r[a+'_to_'+b]=compare(y[mask],picks[a][mask],picks[b][mask],fill[mask])
    assert sum(result[k]['n'] for k in result if k!='all')==len(y)
    return result


def run():
    import fcntl
    with (C/'lock').open('r') as handle:
        fcntl.flock(handle,fcntl.LOCK_SH)
        y,picks,fill,cur=inputs()
        groups=breakdown(y,picks,fill)
        for (a,b),key in zip(ARMS,('original','ordered','calibration_effect')):
            record=groups['all'][a+'_to_'+b]
            assert all(abs(record[k]-cur['all'][key][k])<1.e-10 for k in ('old','new','delta'))
            assert all(record[k]==cur['all'][key][k] for k in ('gains','losses'))
        report=dict(status='completed',n=len(y),groups=groups,eps=EPS,
            metric='Held training ray-interval overlap only. Regret is best of three minus new choice.',
            fill='Volume / box volume. Spread uses all three. Direction uses selected pair. Missing never imputed.',
            sources={p.name:digest(p/'report.json') for p in (C,F,P,B)},script=digest(Path(__file__)))
        write(OUT/'report.json',json.dumps(report,sort_keys=True,allow_nan=False).encode(),immutable=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    run()

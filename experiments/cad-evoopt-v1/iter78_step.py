"""Unseen training queries relative to the CAD checks. Paired tests of step size and datum."""
import os,fcntl
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from bench_manifest import read,digest
from iter5_interval import shape,iou,sanity
from iter9_selective import summary
from iter73_physical import VOTE,FIT,OLD,PRIOR,phys,SOURCE,setup,pin
from iter77_datum import delta,SRC,TRI,geometry,meshes,SOURCE as PHYSICAL

OUT=SRC.parent/'stretch_factorial'
ARMS=['original','full','face','half','half_face']
METRICS=['raw','translated','scaled']
N=96


def inputs():
    assert digest(SRC/'report.json')==PHYSICAL and digest(VOTE/'report.json')==SOURCE
    assert digest(VOTE/'blind.json')==read(VOTE/'report.json')['blind']
    assert digest(FIT/'report.json')==read(VOTE/'protocol.json')['source']
    assert digest(FIT/'blind.json')==read(FIT/'report.json')['blind']
    assert digest(OLD/'report.json')==read(VOTE/'protocol.json')['cut']
    items,pairs,_=setup()
    omitted=set()
    for folder in (phys.prior_trial.OUT,PRIOR,SRC):
        assert digest(folder/'protocol.json')==read(folder/'report.json')['protocol']
        omitted.update(x['q'] for x in read(folder/'protocol.json')['sample'])
    assert len(omitted)==288
    selection=read(VOTE/'blind.json')['plans']
    rows=[]
    for (q,j),a,b in zip(pairs,read(OLD/'blind.json')['rows'],read(FIT/'blind.json')['rows'],strict=True):
        assert a['q']==b['q']==q and a['candidate']==b['candidate']==j
        if q in omitted or selection.get(str(q),[0,1])[1]!=2:continue
        rows.append(dict(q=q,j=j,cut=bool(a.get('extra')),stretch=b['stretch']))
    assert len(rows)==1375 and sum(t['cut'] for t in rows)==251
    return items,rows


def variant(c,d,stretch,fraction):
    x=1+fraction*(stretch-1)
    scale=x*d.max()/(d*x).max()
    assert np.isclose(max(d*scale),d.max())
    return [scale.tolist(),delta(c,d,scale).tolist()]


def seal(items,rows):
    ids=sorted({v['j'] for v in rows})
    points={k:b for k,b in meshes(items,ids)}
    assert set(points)==set(ids)
    proposals=[]
    for row in rows:
        c,d=geometry(points[row['j']])
        versions=[variant(c,d,np.array(row['stretch']),f) for f in (1.,.5)]
        proposals.append(dict(**row,variants=versions))
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),rows=proposals))
    return points


def compare(a,b,side):
    # Translation of b within its own original frame preserves the two aligned scores.
    return [iou(a[j],b[j],side) for j in range(3)]


def assess(row,points,side):
    def vertices(i):
        return np.frombuffer(points[i],dtype=TRI,offset=84)['points'].astype(float)
    c,d=geometry(points[row['j']])
    src=vertices(row['j'])
    target=shape(vertices(row['q']))
    records=[compare(target,shape(src),side)]
    for scale,shift in row['variants']:
        s=(src-c)*scale+c
        trial=shape(s)
        scores=compare(target,trial,side)
        raw=iou(target[0],(s+shift,trial[0][1]),side) if any(shift) else scores[0]
        records.extend([scores,[raw,*scores[1:]]])
    return dict(scores=[[v for v,_ in group] for group in records],odd=max(n for group in records for _,n in group))


def table(x):
    assert np.isfinite(x).all() and x.max()<=1.000001 and x.min()>=0
    assert np.allclose(x[:,1,1:],x[:,2,1:]) and np.allclose(x[:,3,1:],x[:,4,1:])
    raw=x[:,:,0]
    ans={}
    for a,b in [(0,1),(1,2),(1,3),(2,4),(0,4)]:
        ans[ARMS[b]+'_vs_'+ARMS[a]]=summary(raw[:,a],raw[:,b])
    ans['half_face_vs_original_scaled']=summary(x[:,0,2],x[:,4,2])
    return dict(n=len(x),means={k:dict(zip(METRICS,m.tolist())) for k,m in zip(ARMS,x.mean(0))},paired=ans)


def run():
    sanity()
    c,d=np.array([5.,-2.,.4]),np.array([10.,4.,2.])
    sc,dx=variant(c,d,np.array([1.,.8,1.2]),.5)
    assert np.allclose(sc,[1.,.9,1.1]) and np.allclose(dx,[0.,.2,0.])
    items,rows=inputs()
    pin(OUT/'protocol.json',dict(n=len(rows),source=SOURCE,omitted=288,physical=PHYSICAL,side=N,
        scripts={k:digest(Path(k+'.py')) for k in ('iter78_step','iter77_datum','iter5_interval','iter73_physical')},
        arms=ARMS,metrics=METRICS,scope='Training mesh proxy only. Exclude 288 previous CAD queries. No post-selection by truth. Original is always uncut.',
        primary='1124 cases not assigned cuts. Half-stretch with anchored endpoints must improve both original Raw and scaled with paired lower95>0 and exceed full centered Raw. Also report 251 cut cases without making cuts.'))
    phys.state('plans')
    points=seal(items,rows)
    frozen=read(OUT/'sealed.json')
    assert frozen['protocol']==digest(OUT/'protocol.json')
    sample=frozen['rows']
    ids=set(r['q'] for r in sample)-points.keys()
    phys.state('load_references')
    points.update(meshes(items,sorted(ids)))
    phys.state('proxy')
    scores=[]
    with ThreadPoolExecutor(4) as pool:
        for r in pool.map(lambda v:assess(v,points,N),sample):
            scores.append(r)
            if len(scores)%25==0:phys.state('proxy',len(scores))
    pin(OUT/'paired.json',scores)
    values=np.array([r['scores'] for r in scores])
    assert values.shape==(1375,5,3)
    cuts=np.array([p['cut'] for p in sample])
    main=table(values[~cuts])
    diffs=main['paired']
    ok=all(diffs[k]['ci95'][0]>0 for k in ('half_face_vs_original','half_face_vs_original_scaled'))
    ok=ok and main['means']['half_face']['raw']>main['means']['full']['raw']
    pin(OUT/'report.json',dict(status='completed',passed=bool(ok),n=len(sample),metrics=METRICS,
        protocol=frozen['protocol'],seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json'),
        odd_cases=sum(r['odd']>0 for r in scores),max_odd=max(r['odd'] for r in scores),
        main=main,cut_stratum=table(values[cuts]),all=table(values)))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(13)
    phys.OUT=OUT
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                phys.state('verify')
                run()
                phys.state('completed',1375)
            except Exception:
                phys.state('attention_required')
                raise

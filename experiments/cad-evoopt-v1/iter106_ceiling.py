"""Exploratory upper bounds on 512 training-library queries. No new selection policy."""
import hashlib, os, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
        os.environ[name]='1'

import numpy as np
from bench_manifest import RUN, digest, lines, publish, read

OUT=RUN/'iteration2/volume_ceiling'
SOURCE='a746e51a3ec924dc63319a3915d208d8b15d772ac0075687cd45aa3788719070'
SAMPLE='b10024be407a6462c6b77a536894a1bddb03da17a7bab7072b836c98fc861c3a'
SIZE,BLOCK=512,32


def split():
    idx=np.sort(np.random.default_rng(42).choice(1840,SIZE,replace=False)).astype('<i4')
    assert hashlib.sha256(idx.tobytes()).hexdigest()==SAMPLE
    return idx,np.setdiff1d(np.arange(1840),idx)


def masks(v,occ,valid,picks):
    r=np.arange(len(v))
    base=picks[:,0]
    assert np.array_equal(base,v[:,:3].argmax(1))
    eligible=valid & valid[r,base,None] & (np.arange(24)>=3)
    eligible &= (occ-occ[r,base,None]).min(2)>.002
    strict=eligible & (v>v[r,base,None])
    for m in (eligible,strict):m[r,base]=True
    assert np.array_equal(np.where(strict,v,-np.inf).argmax(1),picks[:,2])
    return eligible,strict


def diagnostic(v,y,picks,eligible,strict,summary):
    r=np.arange(len(y))
    b,u,g,s=picks.T
    base,guard=y[r,b],y[r,g]
    near=y[:,:3].max(1)
    far=y[:,3:].max(1)
    full=np.maximum(near,far)
    fixed=np.maximum(base,far)
    material,protected=[np.where(m,y,-np.inf).max(1) for m in (eligible,strict)]
    ladder=[guard,protected,material,fixed,full]
    assert np.all(np.diff(ladder,axis=0)>=0)
    def calibration(pred,actual):
        if not pred.size:return dict(n=0)
        return dict(n=pred.size,predicted=float(pred.mean()),actual=float(actual.mean()),
                    overestimate=float((pred-actual).mean()),mae=float(abs(pred-actual).mean()))
    bands={}
    for lo,hi in ((0,3),(3,8),(8,16),(16,24)):
        j=lo+v[:,lo:hi].argmax(1)
        bands[f'{lo+1}-{hi}']=dict(all=calibration(v[:,lo:hi],y[:,lo:hi]),
            winner=calibration(v[r,j],y[r,j]),gain=calibration(v[r,j]-v[r,b],y[r,j]-base))
    def switches(j):
        gap=v[r,j]-v[r,b]
        delta=y[r,j]-base
        idx=j>=3
        def group(t):
            return dict(**calibration(gap[t],delta[t]),wins=int(sum(delta[t]>1.e-6)),
                        losses=int(sum(delta[t]<-1.e-6)),severe=int(sum(delta[t]<-.10)),
                        contribution=float(delta[t].sum()/len(y)))
        return dict(all=group(idx),small=group(idx&(gap<=.02)),large=group(idx&(gap>.02)))
    keys=('rerank_admitted','relax_volume','relax_material','reselect_first_three')
    return dict(n=len(y),base=float(base.mean()),guard=summary(base,guard),
        unrestricted=summary(base,y[r,u]),shifted=summary(base,y[r,s]),
        oracle={k:float(a.mean()) for k,a in zip(('k3','k24','fixed_base_far','material','protected'),
                                                 (near,full,fixed,material,protected))},
        far_beats_best_three=int(sum(far>near+1.e-6)),width_gain=summary(near,full),
        headroom={k:summary(a,c) for k,a,c in zip(keys,ladder,ladder[1:])},
        calibration=bands,guard_switches=switches(g),unrestricted_switches=switches(u))


def cached(idx,q,picks,src):
    # Overlay only the sampled rows. Repeated judgments must agree exactly.
    rows=read(src.PAIRS/'labels.json')[src.NFIT+src.START:]
    prior=read(src.WIDE/'paired.json')
    wins=read(src.WIDE/'sealed.json')['winners']
    result=read(src.OUT/'paired.json')
    known=np.full((len(idx),24,2),np.nan)
    for n,i in enumerate(idx):
        assert rows[i]['i']==q[n]
        known[n,:3]=rows[i]['scores']
        for cols,values in (([wins[str(k)][i] for k in src.w.WIDTHS],prior[i]),(picks[n],result[i])):
            for j,value in zip(cols,values,strict=True):
                assert np.isnan(known[n,j]).all() or np.array_equal(known[n,j],value)
                known[n,j]=value
    return known


def blobs(items,requested):
    # iter5_voxel.meshes uses four workers. Stream the same two columns serially here.
    from iter5_voxel import TRAIN,PARENT,pq
    lookup={items[i]['id']:i for i in requested}
    groups={}
    for row in lines(PARENT):
        if row['id'] in lookup:groups.setdefault(row['shard'],[]).append(row)
    data={}
    for shard,rows in groups.items():
        path=(TRAIN/shard).resolve()
        assert path.is_relative_to(TRAIN/'data/train')
        t=pq.read_table(path,columns=['uuid','stl_file'],use_threads=False,pre_buffer=False)
        for a in rows:
            assert t.column(0)[a['row']].as_py()==a['id']
            data[lookup[a['id']]]=t.column(1)[a['row']].as_py()
        del t
    assert data.keys()==requested
    return data


def state(phase,n=0,**extra):
    publish(OUT/'state.json',dict(phase=phase,n=n,total=SIZE,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**extra))


def measure(items,q,ids,known,seal,proxy,pin):
    from resource import getrusage,RUSAGE_SELF
    started=time.monotonic()
    todo=[np.flatnonzero(np.isnan(a[:,0])) for a in known]
    blocks=[(OUT/'blocks'/f'{a}.json',range(a,a+BLOCK)) for a in range(0,SIZE,BLOCK)]
    missing={int(j) for path,group in blocks if not path.exists() for i in group
             for j in (q[i],*ids[i,todo[i]])}
    state('meshes',meshes=len(missing))
    refs=blobs(items,missing) if missing else {}
    loaded=time.monotonic()
    def one(i):
        target=proxy.geom(refs[q[i]])
        for j in todo[i]:
            p=proxy.poses(proxy.geom(refs[ids[i,j]]),target)
            known[i,j]=max(p['scores']),p['odd_max']
    warm=False
    with ThreadPoolExecutor(3) as pool:
        for path,group in blocks:
            start=time.monotonic()
            if not path.exists():
                batch=list(group)
                if not warm:
                    one(batch.pop(0))
                    warm=True
                list(pool.map(one,batch))
                pin(path,dict(seal=seal,start=group.start,values=known[group].tolist(),
                    seconds=time.monotonic()-start,mesh_seconds=loaded-started,
                    elapsed=time.monotonic()-started,peak_rss_mib=getrusage(RUSAGE_SELF).ru_maxrss/1024))
            d=read(path)
            assert d['seal']==seal and d['start']==group.start
            a=np.array(d['values'])
            old=np.isfinite(known[group])
            assert a.shape==(BLOCK,24,2) and np.isfinite(a).all()
            assert np.array_equal(a[old],known[group][old]) and a.min()>=0 and a[:,:,0].max()<=1.000001
            known[group]=a
            state('proxy',group.stop,seconds=d['seconds'],peak_rss_mib=d['peak_rss_mib'])
    return sum(map(len,todo))


def run():
    import iter104_volume as src
    from iter2_joint import pin
    state('verify')
    assert digest(src.OUT/'report.json')==SOURCE and digest(src.WIDE/'report.json')==src.w.SOURCE
    for folder in (src.OUT,src.WIDE):
        r=read(folder/'report.json')
        for name,key in [('sealed','seal'),('paired','pairs'),('protocol','protocol')]:
            assert digest(folder/(name+'.json'))==r[key]
        assert all(digest(Path(__file__).with_name(k))==v for k,v in read(folder/'protocol.json')['scripts'].items())
    assert digest(src.PAIRS/'report.json')==read(src.WIDE/'protocol.json')['data']
    assert digest(src.PAIRS/'labels.json')==read(src.PAIRS/'report.json')['labels']
    a=read(src.OUT/'sealed.json')
    old=read(src.WIDE/'sealed.json')
    assert a['protocol']==digest(src.OUT/'protocol.json') and src.proxy.N==96
    assert a['targets']==old['targets'] and a['ids']==old['ids'] and len(a['targets'])==1840
    idx,reserved=split()
    q,ids,v,valid,picks=[np.array(a[k])[idx] for k in ('targets','ids','volume','valid','choices')]
    occ=np.asarray(a['occupancy'])[:,idx]
    assert np.array_equal(src.choose(v,occ,valid),picks)
    eligible,strict=masks(v,occ[0],valid,picks)
    items,train,held=src.population()
    assert np.array_equal(held[src.START:],a['targets']) and np.isin(ids,train).all()
    assert ids.shape==(SIZE,24) and all(len(set(t))==24 for t in ids)
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),source=SOURCE,wide=src.w.SOURCE,
        scope='Exploratory train-library only. Reserved rows already used in prior screens, no new measurements.',
        seed=42,index_sha256_le_i32=SAMPLE,indices=idx.tolist(),reserved=reserved.tolist(),
        targets=q.tolist(),ids=ids.tolist(),picks=picks.tolist(),margin=.002,odd_fraction=.005,
        metric='max of seven 96-grid mesh overlaps, not official OCCT',severe_loss=-.10,gap_cut=.02))
    seal=digest(OUT/'protocol.json')
    scores=cached(idx,q,picks,src)
    count=measure(items,q,ids,scores,seal,src.proxy,pin)
    pin(OUT/'paired.json',scores.tolist())
    stable=scores[:,:,1].max(1)<=.005*src.proxy.N**2
    def report(m):
        return diagnostic(v[m],scores[m,:,0],picks[m],eligible[m],strict[m],src.summary) if m.any() else dict(n=0)
    first=read(OUT/'blocks/0.json')
    pin(OUT/'report.json',dict(status='completed',exploratory=True,n=SIZE,reserved=len(reserved),
        measurements=count,cached=SIZE*24-count,protocol=seal,pairs=digest(OUT/'paired.json'),
        first_batch={k:first[k] for k in ('seconds','elapsed','mesh_seconds','peak_rss_mib')},
        metric=read(OUT/'protocol.json')['metric'],all=report(np.ones(SIZE,bool)),clean=report(stable)))


if __name__=='__main__':
    import fcntl
    os.umask(0o077)
    os.nice(16)
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                state('completed',SIZE)
            except Exception:
                state('attention_required')
                raise

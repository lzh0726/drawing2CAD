"""Volume-fraction estimator. Disjoint training library only, image features at deployment."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os, fcntl, base64
import numpy as np
import pyarrow.parquet as pq
from bench_manifest import SIM, RUN, digest, read, lines, publish
from iter2_joint import pin
from iter2_index import PARENT, TRAIN, query
from iter2_retrieval import POOL, CACHE

OUT=RUN/'iteration2/fill_train'
AUX=Path('/data/lzh/cache/cad_evoopt_v1/fill_train')
TRI=np.dtype([('normal','<f4',(3,)),('points','<f4',(3,3)),('attr','<u2')])


def mesh(raw):
    if not raw or len(raw)<=84 or len(raw)!=84+50*int.from_bytes(raw[80:84],'little'):return 0.
    v=np.frombuffer(raw,dtype=TRI,offset=84)['points'].astype('float64')
    if not np.isfinite(v).all():return 0.
    low=v.min((0,1))
    d=v.max((0,1))-low
    if d.min()<=0:return 0.
    a,b,c=((v-low)/d).transpose(1,0,2)
    return float(abs(np.einsum('ij,ij->',a,np.cross(b,c)))/6)


def labels(items):
    train={s['id']:s for s in lines(PARENT)}
    groups=defaultdict(list)
    for s in items:
        row=train[s['id']]
        assert s['reference_status']=='valid'
        groups[row['shard']].append(row)
    def block(part):
        name,g=part
        p=(TRAIN/name).resolve()
        assert p.is_relative_to(TRAIN/'data/train')
        df=pq.read_table(p,columns=['uuid','stl_file'],use_threads=False)
        values={}
        for row in g:
            j=row['row']
            assert df.column(0)[j].as_py()==row['id']
            values[row['id']]=mesh(df.column(1)[j].as_py())
        return values
    all_values={}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for d in pool.map(block,groups.items()):
            all_values.update(d)
            publish(OUT/'progress.json',dict(pid=os.getpid(),scanned=len(all_values)))
    return np.array([all_values[s['id']] for s in items])


def feat(a):
    g=a.reshape(-1,3,8,32,32).astype('float32')/255.
    m,v,e=[g[:,k] for k in range(3)]
    lin=(np.arange(32,dtype='float32')-15.5)/16.
    x,y=np.meshgrid(lin,lin)
    area=m.sum((-2,-1)).clip(.001)
    def s(f):return f.sum((-2,-1))/area
    box=(m.max(2)>.4).sum(-1)*(m.max(3)>.4).sum(-1)
    gx=np.abs(np.diff(m,axis=2)).sum((-2,-1))
    gy=np.abs(np.diff(m,axis=3)).sum((-2,-1))
    vals=[area/1024,area/np.maximum(box,1),s(v),s(v*v),s(e),s(m*m),s(e*m),s(e*e),s(v*e),s(m*v),
          s(m*x),s(m*y),s(m*x*x),s(m*y*y),s(m*x*y),gx/area,gy/area,
          (gx+gy)**2/area,s(m*(x*x+y*y)**2),s(e*(x*x+y*y)),s(v*(x*x+y*y))]
    for threshold in (.3,.5,.6,.65,.7,.8):
        vals.append(s((v>threshold)*m))
    u=np.stack(vals,axis=2)
    return np.concatenate([u.mean(1),u.std(1),u.max(1),u.min(1),area[:,:4]/1024],axis=1).astype('float64')


def design(x,m):
    z=np.clip((x-m['mu'])/m['std'],-4,4)
    return np.concatenate([z,np.tanh(z@m['random']+m['bias'])],axis=1)


def predict(x,m):
    return np.clip(m['avg']+design(x,m)@m['weights'],.01,1.)


def fit(x,y):
    rng=np.random.default_rng(42)
    m=dict(mu=x.mean(0),std=x.std(0).clip(1.e-6),avg=y.mean(),
           random=rng.normal(0,1/np.sqrt(x.shape[1]),(x.shape[1],768)),bias=rng.uniform(-.9,.9,768))
    z=design(x,m)
    m['weights']=np.linalg.solve(z.T@z+12*np.eye(z.shape[1]),z.T@(y-m['avg']))
    return m


def crosscheck(items,y,ix):
    from score_stage import p1
    def one(idx):
        q=items[idx]
        step=Path(q['step_path'])
        assert digest(step)==q['step_sha256']
        g=p1.bridge.sandbox_run(dict(step_b64=base64.b64encode(step.read_bytes()).decode()),timeout=180)
        return abs(y[idx]-g['volume']/np.prod(g['dimensions']))
    with ThreadPoolExecutor(max_workers=4) as ex:
        d=np.array(list(ex.map(one,ix)))
    return dict(n=len(ix),median=float(np.median(d)),within_02=int(sum(d<.02)),maximum=float(d.max()))


def run():
    audit=read(SIM/'split_audit.json')
    assert audit['status']=='passed' and digest(PARENT)==audit['pool_candidates_sha256']
    assert not any(audit['intersections'].values())
    assert digest(POOL)==read(CACHE/'protocol.json')['pool']==read(SIM/'retrieval/reference_pool_audit.json')['pool20k_sha256']
    items=lines(POOL)
    assert len({v['id'] for v in items})==len(items)==20000
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),pool=digest(POOL),seed=42,internal=2000,
        evaluation='first 2000 shuffled valid IDs withheld; 32 STL vs OCCT checks; MAE vs median and balanced recall of extremes',
        gate='32 checks with >=30 within .02, MAE reduction >= .03 and recall >= .75 averaged across <=.20 and >=.50'))
    lp=AUX/'labels.npy'
    if not lp.exists():
        raw=labels(items)
        with lp.with_suffix('.tmp').open('wb') as f:np.save(f,raw)
        lp.with_suffix('.tmp').replace(lp)
    y=np.load(lp,allow_pickle=False)
    good=np.flatnonzero((y>0)&(y<1.0001))
    assert len(good)>=19000
    k=np.random.default_rng(42).permutation(good)
    test,train=k[:2000],k[2000:]
    x=[]
    for j in range(0,20000,400):
        a=np.load(CACHE/(str(j)+'.npy'),allow_pickle=False)
        assert np.array_equal(query(items[j])[0],a[0])
        x.append(feat(a))
    x=np.concatenate(x)
    check=crosscheck(items,y,test[:32])
    m=fit(x[train],y[train])
    truth=y[test]
    pred=predict(x[test],m)
    base=np.abs(truth-np.median(y[train])).mean()
    mae=np.abs(pred-truth).mean()
    low=truth<=.2;high=truth>=.5
    below=np.mean(pred[low]<.35);above=np.mean(pred[high]>=.35)
    passed=bool(check['within_02']>=30 and base-mae>=.03 and (below+above)/2>=.75)
    np.savez(AUX/'ridge.npz',**m)
    publish(OUT/'report.json',dict(train=len(train),internal=2000,excluded=int(len(items)-len(good)),check=check,
        low=int(low.sum()),high=int(high.sum()),low_recall=below,high_recall=above,balanced=(below+above)/2,
        baseline_mae=base,mae=mae,correlation=np.corrcoef(pred,truth)[0,1],advance=passed,
        model=digest(AUX/'ridge.npz'),labels=digest(lp)))


if __name__=='__main__':
    os.umask(0o077)
    OUT.mkdir(exist_ok=True,parents=True)
    AUX.mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()

"""Complete unaffected training comparisons and bound, never impute, any unresolved geometry."""
import base64,fcntl,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from bench_manifest import read,digest
from iter2_joint import pin,sha,FIELDS,NORM
from iter88_packet import ROOT,PLAN,SEAL,DEST,population,p1,BASE
from iter60_trial import state
import iter60_trial as meter
from iter80_transfer import bootstrap

OUT=ROOT.parent/'resize_remainder'
ORD=ROOT.parent/'order_physical'


def intervals(group,tasks,rows,attach,extra):
    # Identical programs have identical scores, even when the score itself is unavailable.
    n=len(group)
    bounds=np.zeros((2,3,n,len(FIELDS)))
    same=np.zeros((3,n),bool)
    unresolved=[]
    for j,t in enumerate(tasks):
        idx=t['index']
        data=rows[j]
        mid=attach[j]
        if isinstance(mid,int):
            data=dict(data,mid=dict(key='supplement',metrics=extra[mid]['final']))
            mid='mid'
        for k,(a,b) in enumerate([('original','final'),('cut','final'),(mid,'final')]):
            q,v=data[a],data[b]
            if q['key']==v['key']:
                same[k,idx]=True
                continue
            if q['metrics'] is None or v['metrics'] is None:
                unresolved.append([j,k])
            for z in (0,1):
                left=np.array([q['metrics'][f] if q['metrics'] is not None else 1-z for f in FIELDS],float)
                right=np.array([v['metrics'][f] if v['metrics'] is not None else z for f in FIELDS],float)
                bounds[z,k,idx]=right-left
    assert (bounds[0]<=bounds[1]).all()
    out={}
    for k,name in enumerate(('over_first_fit','over_rank_only','over_resize_winner')):
        lo,hi=bounds[:,k]
        c,d=bootstrap(lo,group),bootstrap(hi,group)
        out[name]=dict(unknown=sum(g==k for j,g in unresolved),equal=int(same[k].sum()),
            metric={f:dict(low=float(lo[:,i].mean()),high=float(hi[:,i].mean()),outer95=[float(c[i,0]),float(d[i,1])])
                    for i,f in enumerate(FIELDS)})
    return out


def run():
    state('verify')
    assert digest(ROOT/'protocol.json')==PLAN and digest(ROOT/'sealed.json')==SEAL
    cfg=read(ROOT/'protocol.json')
    frozen=read(ROOT/'sealed.json')
    assert all(digest(Path(k+'.py'))==v for k,v in cfg['scripts'].items())
    origin=read(DEST/'protocol.json')
    assert origin['seal']==SEAL and len(origin['prior'])==515
    assert all(digest(ROOT/'scores'/k)==v for k,v in origin['prior'].items())
    fp=''.join(digest(BASE/f) for f in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==origin['original']
    supplement=read(ORD/'extra.json')
    assert supplement['protocol']==digest(ORD/'protocol.json') and supplement['pairs']==digest(ORD/'paired.json')
    assert read(ORD/'protocol.json')['original']==PLAN and supplement['scoring']==fp
    assert len(cfg['tasks'])==len(frozen['rows'])==658 and len(cfg['groups'])==2048
    items,train,_=population()
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),source=SEAL,transport=digest(DEST/'protocol.json'),
        scorer=fp,supplement=digest(ORD/'extra.json'),excluded=[246],n=2048,
        rule='Never impute an unavailable OCCT value. For each nonidentical unresolved pair keep the full difference interval; identical outputs cancel. No release.'))
    def one(j):
        t=cfg['tasks'][j]
        assert t['q'] in train
        ref=items[t['q']]
        path=Path(ref['step_path']).resolve()
        assert path.is_relative_to(Path('/data/lzh/cache/sim_sft_v1/pool_assets')) and digest(path)==ref['step_sha256']
        f=ROOT/'blind'/f'{j:03d}.json'
        assert digest(f)==frozen['rows'][j]
        v=read(f)
        blob=None
        cache={}
        def get(code):
            nonlocal blob
            key=sha(ref['step_sha256']+fp+code)+'.json'
            if key not in cache:
                dst=(ROOT if key in origin['prior'] else OUT)/'scores'/key
                if j==246:
                    cache[key]=dict(key=key,metrics=None)
                else:
                    if not dst.exists():
                        if blob is None:blob=base64.b64encode(path.read_bytes()).decode()
                        assert len(blob)+6*len(code)+4096<32*1024**2
                        r=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',blob)
                        timeout=r.get('status')=='scoring_timeout'
                        pin(dst,dict({k:0 if timeout else r[k] for k in FIELDS},timeout=timeout))
                    val=read(dst)
                    assert all(0<=val[k]<=1.000001 for k in FIELDS)
                    cache[key]=dict(key=key,metrics=val)
            return cache[key]
        return {k:get(v[k]) for k in ('original','cut','final')}
    state('occt')
    rows=[]
    with ThreadPoolExecutor(3) as workers:
        for r in workers.map(one,range(658)):
            rows.append(r)
            state('occt',len(rows))
    used={v['key'] for row in rows for v in row.values() if v['metrics'] is not None}
    assert set(origin['prior'])<=used
    assert [j for j,x in enumerate(rows) if any(z['metrics'] is None for z in x.values())]==[246]
    pin(OUT/'paired.json',rows)
    data=intervals(cfg['groups'],cfg['tasks'],rows,read(ORD/'protocol.json')['attach'],read(ORD/'paired.json'))
    timeouts=sum(any(v['metrics'] and v['metrics']['timeout'] for v in x.values()) for x in rows)
    pin(OUT/'report.json',dict(status='bounded_only',n=2048,completed=657,unchanged=1390,unresolved=[246],eligible=False,
        receipts=len(used),timeouts=timeouts,protocol=digest(OUT/'protocol.json'),pairs=digest(OUT/'paired.json'),bounds=data))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(14)
    meter.OUT=OUT
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                state('bounded_only',657)
            except Exception:
                state('attention_required')
                raise

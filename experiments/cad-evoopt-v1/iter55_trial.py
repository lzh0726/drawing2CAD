"""Stratified check of physical transfer on locked training edits only."""
import base64,fcntl,os,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from bench_manifest import digest,read,lines,publish
from iter2_bank import cp
from iter2_joint import FIELDS,NORM,BASE,pin,sha
from iter5_voxel import population,TRAIN,PARENT
from iter5_pairs import NFIT,OUT as PAIRS
from iter55_cut import frame,append,execute,check
from iter55_stats import summarize
import iter54_repeat as pilot

OUT=pilot.OUT.parent/'cut_trials'
SOURCE='83b0c4b1dfbb6504decd93f45d7a016ca9406900e3bf5dcafe182a12d88f7ef8'


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,at=time.time(),pid=os.getpid(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def sample():
    assert digest(pilot.OUT/'report.json')==SOURCE
    r=read(pilot.OUT/'report.json')
    assert r['protocol']==digest(pilot.OUT/'protocol.json') and r['blind']==digest(pilot.OUT/'blind.json')
    assert digest(pilot.s.NEW)==read(pilot.s.D/'report.json')['grid']['grid']
    items,train,held=population()
    lookup={r['id']:r for r in lines(PARENT)}
    rows=read(pilot.OUT/'blind.json')['rows']
    peers=read(PAIRS/'neighbors.json')[:NFIT]
    candidates={a:b for a,b,*_ in peers}
    assert len(rows)==7714 and len({t['q'] for t in rows})==7714
    assert all(candidates[t['q']]==t['candidate']!=t['q'] for t in rows)
    assert set(candidates).isdisjoint(held) and set(candidates.values()).issubset(train)
    rng=np.random.default_rng(42)
    trial=[]
    for label,flag,size in [('once',False,1682),('repeat',True,800)]:
        pop=[t for t in rows if t.get('extra') and bool(t['same'])==flag]
        assert len(pop)==size
        for j in rng.choice(size,32,replace=False):
            t=pop[j]
            trial.append(dict(stratum=label,**{k:t[k] for k in ['q','candidate','first','same']}))
    return items,lookup,trial


def prepare(bridge,items,lookup,trial,grid):
    photos=pilot.s.features()
    protocol=digest(OUT/'protocol.json')
    def task(k):
        t=trial[k]
        path=OUT/'blind'/f'{k:02d}.json'
        if not path.exists():
            j=t['candidate']
            meta=lookup[items[j]['id']]
            src=(TRAIN/meta['shard']).resolve()
            assert src.is_relative_to(TRAIN/'data/train')
            tb=pq.read_table(src,columns=['uuid','stl_file','cadquery_file'],use_threads=False)
            ix=meta['row']
            assert tb.column(0)[ix].as_py()==items[j]['id']
            blob=tb.column(1)[ix].as_py()
            code=tb.column(2)[ix].as_py().decode()
            del tb
            center,dims,volume,step=frame(blob,photos[j,0],grid[j])
            cur=grid[j].astype(float)/255
            initial=cur.sum()
            info=dict(protocol=protocol,index=k,original=code,source=sha(code),rounds=[])
            old=execute(bridge,code)
            if old is None:info['status']='baseline'
            elif (np.max(abs(np.asarray(old['center'])-center))>.002*dims.max()
                    or np.max(abs(np.asarray(old['dimensions'])-dims))>.002*dims.max()
                    or abs(old['volume']/volume-1)>.02):
                info['status']='frame'
            else:
                prev=old
                for boxes in [t['first'],*t['same']]:
                    newcode=append(code,boxes,center,step)
                    cur=pilot.vote(cur,boxes)
                    b=execute(bridge,newcode)
                    if b is None:
                        info['status']='invalid'
                        break
                    frac=1-b['volume']/old['volume']
                    estimate=float(1-cur.sum()/initial)
                    if b['volume']>=prev['volume']*(1-1.e-6) or frac>.300001 or abs(frac-estimate)>.02:
                        info['status']='volume'
                        break
                    info['rounds'].append(dict(code=newcode,sha=sha(newcode),removed=frac,predicted=estimate,
                        drift=float(np.max(abs(np.array(b['center'])-center))/dims.max())))
                    prev,code=b,newcode
                else:info['status']='accepted'
            pin(path,info)
        row=read(path)
        assert row['index']==k and row['protocol']==protocol and row['source']==sha(row['original'])
        assert all(sha(a['code'])==a['sha'] for a in row['rounds'])
        assert len(row['rounds'])<=1+len(t['same'])
        return digest(path)
    hashes=[]
    state('replay')
    with ThreadPoolExecutor(6) as pool:
        for h in pool.map(task,range(len(trial))):
            hashes.append(h)
            state('replay',len(hashes))
    pin(OUT/'sealed.json',dict(protocol=protocol,rows=hashes))

def assess(items,trial,grid):
    seal=read(OUT/'sealed.json')
    assert seal['protocol']==digest(OUT/'protocol.json') and len(seal['rows'])==len(trial)==64
    from score_stage import p1
    fp=''.join(digest(p1.LEGACY/f) for f in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==read(BASE/'metrics/C.json')['scoring_implementation']
    def score(k):
        t=trial[k]
        path=OUT/'blind'/f'{k:02d}.json'
        assert digest(path)==seal['rows'][k]
        row=read(path)
        ref=items[t['q']]
        src=Path(ref['step_path']).resolve()
        assert src.is_relative_to(Path('/data/lzh')) and 'holdout' not in src.parts
        assert digest(src)==ref['step_sha256']
        step=base64.b64encode(src.read_bytes()).decode()
        def metric(code):
            dst=OUT/'scores'/(sha(ref['step_sha256']+fp+code)+'.json')
            if not dst.exists():
                v=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',step)
                timeout=v.get('status')=='scoring_timeout'
                pin(dst,dict(**{f:0 if timeout else v[f] for f in FIELDS},timeout=timeout))
            return read(dst)
        base=metric(row['original'])
        first=metric(row['rounds'][0]['code']) if row['rounds'] else base
        final=metric(row['rounds'][-1]['code']) if len(row['rounds'])>1 else first
        a,b=grid[[t['q'],t['candidate']]].astype(float)/255
        once=pilot.first(b,t['first'])
        assert not np.array_equal(once,b)
        changed=pilot.apply(once,t['same'])
        delta=pilot.aligned(a[None],np.stack([b,once,changed])[None])[0]
        return dict(stratum=t['stratum'],status=row['status'],before=base,first=first,after=final,
            changed=bool(row['rounds']),extra=len(row['rounds'])>1,
            timeout=any(z['timeout'] for z in (base,first,final)),proxy_delta=float(delta[2]-delta[0]),
            measured=row['rounds'][-1]['removed'] if row['rounds'] else None,
            drift=row['rounds'][-1]['drift'] if row['rounds'] else None)
    cases=[]
    state('occt')
    with ThreadPoolExecutor(5) as workers:
        for v in workers.map(score,range(len(trial))):
            cases.append(v)
            state('occt',len(cases))
    pin(OUT/'paired.json',cases)
    stats=summarize(cases)
    z=stats['weighted']['after_vs_before']
    timeouts=sum(v['timeout'] for v in cases)
    edited=sum(v['changed'] for v in cases)
    # Diagnostic only: this does not promote a method to held-out evaluation.
    feasible=(edited>=58 and not timeouts and z[NORM]['ci95'][0]>0 and z['valid_single']['delta']>=0)
    pin(OUT/'report.json',dict(**stats,status='completed',passed=bool(feasible),timeouts=timeouts,edited=edited,
        multi=sum(v['extra'] for v in cases),center_shift_gt_1pct=sum((v['drift'] or 0)>.01 for v in cases),
        scoring=fp,protocol=seal['protocol'],seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json')))


def run():
    state('verify')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    items,lookup,trial=sample()
    cp.OUT=OUT
    bridge=cp.sandbox()
    assert digest(OUT/'sandbox/cad_worker_a6000.py')=='f4d34ed8c22831948c92b04a55b5c45b479c1992c752616cade6f9e8ad141568'
    check(bridge)
    pin(OUT/'protocol.json',dict(source=SOURCE,sample=trial,seed=42,
        scripts={k:digest(Path(k+'.py')) for k in ['iter55_trial','iter55_stats','iter55_cut','iter54_repeat','iter32_grid','iter36_retry','center_probe']},
        purpose='Training-only transfer check. Keep denominators even when CAD replay fails. 32 single, 32 multiple, 5232 unchanged.',
        rule='Roll back a failed cut to the last valid solid. Reject invalid, unchanged volume, removal >30%, mismatch >2 percentage points.',
        gate='Feasibility only: >=58 edits, zero timeouts, weighted lower95 Norm >0 and no single-solid loss. No promotion.'))
    grid=np.load(pilot.s.NEW,mmap_mode='r',allow_pickle=False)
    prepare(bridge,items,lookup,trial,grid)
    assess(items,trial,grid)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(13)
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                state('completed',64)
            except Exception:
                state('attention_required')
                raise

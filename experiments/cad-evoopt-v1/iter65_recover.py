"""Keep sealed first-pass results. Reconsider volume vetoes only, using shared rays."""
import os,time,fcntl,base64
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import iter60_trial as t
from iter63_check import OUT as DEPTH,SEAL
from iter62_audit import OUT as CHECK
from iter2_joint import FIELDS,NORM,SCALE,RAW,sha,pin
from bench_manifest import digest,read,publish,lines

OUT=DEPTH.parent/'peer_recovery'
SOURCES={DEPTH:'439d9aeee338458d9166d872efdbfea21461fb73ac6ff61d496e6fac209a452e',
         CHECK:'5d45b495168ab3e9b0e3c23df0664a366bbd620b66bc3a6bb6839b025b0d9532'}


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,at=time.time(),pid=os.getpid(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def admit(pred,actual,match):
    if not match:return 'peer_rejected'
    if not pred['usable'] or abs(pred['fine']-actual)>.02:return 'estimate'
    if actual>.300001:return 'volume'
    return 'retry'


def prepare(items,sample):
    assert digest(t.OUT/'sealed.json')==SEAL
    for root,key in SOURCES.items():
        doc=read(root/'report.json')
        assert digest(root/'report.json')==key and doc['protocol']==digest(root/'protocol.json')
    assert read(DEPTH/'report.json')['passed'] and digest(DEPTH/'blind.json')==read(DEPTH/'report.json')['seal']
    prior=read(t.OUT/'sealed.json')
    assert prior['protocol']==digest(t.OUT/'protocol.json')
    assert all(digest(Path(k))==v for k,v in read(t.OUT/'protocol.json')['scripts'].items())
    pred={v['index']:v for v in read(DEPTH/'blind.json')['predictions']}
    check={v['k']:v for v in read(CHECK/'report.json')['cases']}
    assert pred.keys()==check.keys() and len(pred)==88
    gate={}
    for k in sorted(pred):
        f=t.OUT/'blind'/f'{k:03d}.json'
        assert digest(f)==prior['rows'][k]
        orig=read(f)
        assert orig['status']==check[k]['status']
        if orig['status']!='added_volume':continue
        v=pred[k]
        gate[k]=admit(dict(fine=v['fine'],usable=v['odd']<=80 and abs(v['coarse']-v['fine'])<=.010),
                      orig['actual_added'],all(check[k][j]['status']=='match' for j in ('B','C')))
    assert len(gate)==20
    pin(OUT/'protocol.json',dict(prior=SEAL,depth=SOURCES[DEPTH],audit=SOURCES[CHECK],script=digest(Path(__file__)),gate=gate,
        policy='Re-evaluate only volume vetoes with confirmed candidate frames and paired rays. Keep existing cuts and <=30 percent total volume change. No new fit or query labels at choice.',
        criterion='Same 128 queries. Require positive paired lower95 vs first pass for Norm, no drop Raw/Scale/single, zero timeouts, plus the original absolute trial gate. Training diagnostics only.'))
    t.cp.OUT=OUT
    bridge=t.cp.sandbox()
    for n in ['cad_worker_a6000.py','cad_worker_bridge.py']:
        assert digest(OUT/'sandbox'/n)==digest(t.OUT/'sandbox'/n)
    grid=np.load(t.prev.s.NEW,mmap_mode='r',allow_pickle=False)
    assert digest(t.prev.s.NEW)=='5b9ef7f300be3c3034600f6abfd85e72212a0a73c0f656b70246cea8fc23f89a'
    photos=t.prev.s.features()
    lookup={r['id']:r for r in lines(t.PARENT)}
    def fetch(j):return t.piece(j,items,lookup,photos,grid)
    def task(k):
        old=read(t.OUT/'blind'/f'{k:03d}.json')
        status=gate[k]
        code=old['final']
        if status=='retry':
            replay=t.construct(bridge,dict(sample[k],added=pred[k]['fine']),fetch,grid)
            assert replay['original']==old['original'] and old['final']==old['cut']
            if replay['cut']!=old['cut']:status='cut_replay'
            else:
                status=replay['status']
                if status=='merged':code=replay['final']
        changed=code!=old['final']
        assert changed==(status=='merged')
        dst=OUT/'blind'/f'{k:03d}.json'
        if not dst.exists():pin(dst,dict(k=k,status=status,code=code,changed=changed))
        rec=read(dst)
        assert rec['k']==k and rec['changed']==changed and rec['code']==code and rec['status']==status
        return k,digest(dst)
    incoming={}
    with ThreadPoolExecutor(3) as pool:
        for k,h in pool.map(task,gate):
            incoming[str(k)]=h
            state('construct',len(incoming))
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),incoming=incoming))


def assess(items,sample,pops):
    from score_stage import p1
    state('await_previous')
    with (t.OUT/'lock').open('r') as upstream:fcntl.flock(upstream,fcntl.LOCK_SH)
    summary=read(t.OUT/'report.json')
    assert summary['status']=='completed' and summary['seal']==SEAL and digest(t.OUT/'paired.json')==summary['pairs']
    fp=''.join(digest(p1.LEGACY/f) for f in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==summary['scoring']
    sealed=read(OUT/'sealed.json')
    assert sealed['protocol']==digest(OUT/'protocol.json')
    pairs=read(t.OUT/'paired.json')
    old=[r['final'] for r in pairs]
    cases={}
    def measure(k):
        row=cases[k]
        ref=items[sample[k]['q']]
        src=Path(ref['step_path']).resolve()
        assert src.is_relative_to(Path('/data/lzh')) and 'holdout' not in src.parts and digest(src)==ref['step_sha256']
        path=OUT/'scores'/(sha(ref['step_sha256']+fp+row['code'])+'.json')
        if not path.exists():
            step=base64.b64encode(src.read_bytes()).decode()
            v=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+row['code']+'\n```',step)
            timeout=v.get('status')=='scoring_timeout'
            pin(path,dict(**{t:0 if timeout else v[t] for t in FIELDS},timeout=timeout))
        return k,read(path)
    for idx,h in sealed['incoming'].items():
        k=int(idx)
        dst=OUT/'blind'/f'{k:03d}.json'
        assert h==digest(dst) and pairs[k]['status']=='added_volume'
        cases[k]=read(dst)
        pairs[k]['status']=cases[k]['status']
    changed=[k for k,v in cases.items() if v['changed']]
    state('occt')
    with ThreadPoolExecutor(3) as pool:
        for n,(k,score) in enumerate(pool.map(measure,changed),1):
            pairs[k]['final']=score
            state('occt',n)
    overall=t.result(pairs,pops)
    contrast=t.result([dict(v,original=q,cut=q) for v,q in zip(pairs,old,strict=True)],pops)
    inc=contrast['weighted']['over_original']
    ok=overall['passed'] and inc[NORM]['ci95'][0]>0 and all(inc[f]['delta']>=0 for f in (RAW,SCALE,'valid_single'))
    pin(OUT/'changes.json',[dict(k=k,old=old[k],new=pairs[k]['final']) for k in changed])
    pin(OUT/'report.json',dict(n=len(pairs),status='completed',protocol=sealed['protocol'],seal=digest(OUT/'sealed.json'),
        previous=digest(t.OUT/'report.json'),changes=digest(OUT/'changes.json'),passed=bool(ok),new_scores=len(changed),
        outcomes=dict(Counter(v['status'] for v in cases.values())),over_previous=inc,over_original=overall['weighted']['over_original'],
        over_cut=overall['weighted']['over_cut'],prior_gate=overall['passed'],timeouts=overall['timeouts']))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(13)
    for name in ('blind','scores'):(OUT/name).mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('verify')
                items,train,_=t.population()
                p=read(t.OUT/'protocol.json')
                assert np.isin([[v['q'],*v['peers']] for v in p['sample']],train).all()
                if not (OUT/'sealed.json').exists():prepare(items,p['sample'])
                assess(items,p['sample'],p['populations'])
                state('completed',128)
            except Exception:
                state('attention_required')
                raise

"""Training neighbour checks only. No query geometry, STEP scoring or trial updates."""
import fcntl,os,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from bench_manifest import SIM,digest,read,lines,publish
from iter2_retrieval import POOL,CACHE
import iter60_trial as trial

OUT=trial.OUT.parent/'peer_checks'
SOURCE='70ec3e1fb6b9f32855d0d59d4edca054652927a80869f396d0c6828d3e5bf716'
STATUSES={'baseline','frame','cut_failed','cut_volume','intersection_or_fuse','added_volume','merged'}


def frozen():
    path=trial.OUT/'protocol.json'
    assert digest(path)==SOURCE
    protocol=read(path)
    assert all(digest(Path(__file__).with_name(k))==v for k,v in protocol['scripts'].items())
    cases=[(k,r) for k,r in enumerate(protocol['sample']) if r['label'] in ('fill','both')]
    assert Counter(r['label'] for _,r in cases)=={'fill':48,'both':40}
    seal=read(trial.OUT/'sealed.json')
    assert seal['protocol']==SOURCE and len(seal['rows'])==len(protocol['sample'])
    jobs=[]
    for k,r in cases:
        assert len(set([r['q'],*r['peers']]))==4 and all(0<=j<20000 for j in r['peers'])
        src=trial.OUT/'blind'/f'{k:03d}.json'
        h=digest(src)
        assert h==seal['rows'][k]
        item=read(src)
        assert item['protocol']==SOURCE and item['k']==k and item['status'] in STATUSES
        jobs.append((k,r,item,h))
    return jobs


def probe(bridge,code):
    try:
        ret=bridge.sandbox_run(dict(exec_render=True,code=code,render_views=False,cand_timeout=90),timeout=135)
    except bridge.OCCTCandidateError:
        return 'candidate_error',{}
    if not ret.get('ok'):return 'execution_error',{}
    report=ret['report']
    if report['valid_single']:return 'single',report
    return ('multi_solid' if report.get('solid_count',0)>1 else 'invalid'),report


def compare(bridge,code,geom):
    state,v=probe(bridge,code)
    if state!='single':return dict(status=state)
    c,d,vol,_=geom
    center=float(np.max(abs(np.asarray(v['center'])-c))/d.max())
    size=float(np.max(abs(np.asarray(v['dimensions'])-d))/d.max())
    volume=float(abs(v['volume']/vol-1))
    assert np.isfinite([center,size,volume]).all()
    return dict(status='match' if max(center,size)<=.002 and volume<=.02 else 'mismatch',
                center_rel=center,size_rel=size,volume_rel=volume)


def diagnose(bridge,merged,full):
    final,_=probe(bridge,full)
    if final=='single':return dict(stage='not_reproduced',result=final)
    # Keep the exact original checks. A valid common can contain several solids.
    wrapped,rest=merged.rsplit('\noverlap = p1.intersect(p2)\n',1)
    common,union=merged.rsplit('\nresult = cq.Workplane("XY").newObject([p0.fuse(overlap).clean()])',1)
    assert rest and not union
    for name,prefix in [('packaging',wrapped),('intersection',common)]:
        state,_=probe(bridge,prefix+'\nresult = cq.Workplane("XY").newObject([p0])')
        if state!='single':return dict(stage=name,result=state)
    fused=final if full==merged else probe(bridge,merged)[0]
    if full==merged or fused in ('execution_error','candidate_error'):
        return dict(stage='union',result=fused)
    if fused!='single' and fused==final:
        return dict(stage='union',result=final,before_cut=fused)
    return dict(stage='cut_replay',result=final,before_cut=fused)


def audit(bridge,fetch,job):
    k,row,old,_=job
    a,b,c=row['peers']
    status=old['status']
    result=dict(k=k,label=row['label'],status=status,applied=old['applied'],
                retained=old['actual_added'] if status=='merged' else 0.)
    bc=[fetch(b),fetch(c)]
    for key,part in zip(('B','C'),bc):result[key]=compare(bridge,*part)
    if status=='intersection_or_fuse':
        src,frame=fetch(a)
        assert src==old['original'] and old['applied']==len(row['cuts'])
        codes=[src,bc[0][0],bc[1][0]]
        frames=[frame,bc[0][1],bc[1][1]]
        merged=trial.merge(codes,frames)
        full=merged
        for votes in row['cuts']:full=trial.append(full,votes,frame[0],frame[3])
        result['failure']=diagnose(bridge,merged,full)
    return result


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    jobs=frozen()
    assert digest(trial.prev.s.NEW)=='5b9ef7f300be3c3034600f6abfd85e72212a0a73c0f656b70246cea8fc23f89a'
    assert digest(trial.PARENT)==read(SIM/'split_audit.json')['pool_candidates_sha256']
    assert digest(POOL)==read(SIM/'retrieval/reference_pool_audit.json')['pool20k_sha256']
    items=lines(POOL)
    lookup={r['id']:r for r in lines(trial.PARENT)}
    grid=np.load(trial.prev.s.NEW,mmap_mode='r',allow_pickle=False)
    def fetch(j):
        masks=np.load(CACHE/f'{j//400*400}.npy',mmap_mode='r',allow_pickle=False)
        return trial.piece(j,items,lookup,{(j,0):masks[j%400,0]},grid)
    trial.cp.OUT=OUT
    bridge=trial.cp.sandbox()
    for name in ('cad_worker_a6000.py','cad_worker_bridge.py'):
        assert digest(OUT/'sandbox'/name)==digest(trial.OUT/'sandbox'/name)
    protocol=OUT/'protocol.json'
    trial.pin(protocol,dict(source=SOURCE,script=digest(Path(__file__)),blind={str(k):h for k,_,_,h in jobs}))
    def task(job):
        dst=OUT/'checks'/f'{job[0]:03d}.json'
        if not dst.exists():trial.pin(dst,audit(bridge,fetch,job))
        r=read(dst)
        assert r['k']==job[0] and r['status']==job[2]['status']
        return r
    rows=[]
    with ThreadPoolExecutor(3) as pool:
        for row in pool.map(task,jobs):
            rows.append(row)
            state('audit',len(rows))
    counts={key:dict(Counter(r[key]['status'] for r in rows)) for key in ('B','C')}
    failure=Counter(r['failure']['stage']+'/'+r['failure']['result'] for r in rows if 'failure' in r)
    issues=[r for r in rows if any(r[k]['status']!='match' for k in ('B','C'))]
    trial.pin(OUT/'report.json',dict(n=len(rows),status='completed',protocol=digest(protocol),peers=counts,
              failures=dict(failure),flagged=dict(Counter(r['status'] for r in issues)),
              by_status=dict(Counter(r['status'] for r in rows)),cases=rows))


def state(phase,n):
    publish(OUT/'state.json',dict(phase=phase,n=n,pid=os.getpid(),at=time.time(),
            start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(13)
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            state('verify',0)
            try:
                run()
                state('completed',88)
            except Exception:
                state('attention_required',read(OUT/'state.json')['n'])
                raise SystemExit(1) from None

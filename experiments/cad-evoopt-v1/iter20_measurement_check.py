"""Recover missing TRAIN-program measurements from the original blind render.
Fixed repeats, no choice among alternate shapes, no prediction or reference changes.
"""
import fcntl,math,os,time
from pathlib import Path
from bench_manifest import read,lines,publish,digest
from iter2_joint import sha,pin
from iter2_bank import cp,visual,training_code
from iter20_abc import ROOT,PROTOCOL,DATA,MANIFEST

N=ROOT/'neighbors'
G=ROOT/'geometry'
OUT=ROOT/'measurement_check'


def recover(attempts):
    if len(attempts)!=5:return None
    good=[r for r in attempts if r['single']]
    if len(good)<2 or not all(r['match'] for r in good):return None
    ref=good[0]
    for r in good:
        if r['faces']!=ref['faces'] or r['faces']<=0:return None
        for field in ('dims','center','volume'):
            if len(r[field])!=len(ref[field]) or not all(math.isclose(x,y,rel_tol=1e-7,abs_tol=1e-8)
                          for x,y in zip(r[field],ref[field])):return None
    if len(ref['dims'])!=3 or len(ref['center'])!=3 or min(ref['dims'])<=0:return None
    f=ref['volume'][0]/math.prod(ref['dims'])
    return f if math.isfinite(f) and f>0 else None


def replay(bridge,img,code,prev):
    class Capture:
        OCCTCandidateError=bridge.OCCTCandidateError
        def sandbox_run(self,*a,**kw):
            r=bridge.sandbox_run(*a,**kw)
            self.info=r.get('report') or {}
            return r
    cap=Capture()
    score=visual(cap,img,code)
    assert score['sha']==prev['sha']==sha(code)
    v=getattr(cap,'info',{})
    record=dict(single=bool(score['ok']),solids=v.get('solid_count'),match=False)
    if score['ok']:
        assert v['valid_single'] and v['solid_count']==1
        record.update(match=all(abs(score[k]-prev[k])<=1e-6 for k in ('value','reg','wire')),
                  dims=v['dimensions'],center=v['center'],volume=[v['volume']],faces=v['faces'])
    return record


def inputs():
    assert digest(ROOT/'protocol.json')==PROTOCOL
    assert digest(N/'report.json')=='06757213cb8e84ee68038a8e7d671d6b1c6ac44016dacf9670bda88f7cb7fa80'
    assert read(N/'report.json')['seal']==digest(N/'sealed.json')
    assert read(N/'sealed.json')['admission']==digest(N/'admission.json')
    assert digest(N/'original/admitted.json')==read(N/'admission.json')['original']
    assert digest(MANIFEST)==read(DATA/'report.json')['images']
    assert digest(DATA/'view_hashes.json')==read(DATA/'report.json')['assets']
    images={r['id']:r for r in lines(MANIFEST)}
    views=read(DATA/'view_hashes.json')
    peers=read(N/'original/admitted.json')['neighbors']
    jobs=[]
    for r in read(N/'sealed.json')['rows']:
        i=r['id']
        p=N/'blind'/(i+'.json')
        assert digest(p)==r['sha']
        for k,v in read(p)['original'].items():
            if not v['ok']:continue
            h=v['sha']
            measure=G/'measure/cache'/(h+'.json')
            q=read(measure)
            assert q['sha']==h
            if q['ok']:continue
            retry=G/'retry/cache'/(h+'.json')
            assert read(retry)['sha']==h
            if read(retry)['ok']:continue
            code=training_code(peers[i][int(k[8:])])
            assert sha(code)==h and views[i]==[digest(Path(f)) for f in images[i]['images']]
            jobs.append((i,k,images[i],code,v,r['sha'],digest(measure),digest(retry)))
    assert len(jobs)==1
    return jobs[0]


def main():
    i,k,img,src,v,blind,first,second=inputs()
    b=cp.sandbox()
    pin(OUT/'protocol.json',dict(source=PROTOCOL,script=digest(Path(__file__)),
        training_program=v['sha'],blind=blind,measurement=first,retry=second,
        bridge=digest(Path(b.__file__)),worker=digest(Path(b.__file__).with_name('cad_worker_a6000.py')),
        criterion='Five blind repeats. Require >=2 singles. All singles must match the original three image scores within 1e-6, face count exactly, volume/center/extents within rel 1e-7 abs 1e-8. Use first matching measurement.'))
    rows=[]
    for j in range(5):
        dest=OUT/('render%d.json'%j)
        if not dest.exists():pin(dest,replay(b,img,src,v))
        rows.append(read(dest))
        state('replay',n=len(rows))
    f=recover(rows)
    if f is not None:pin(OUT/'supplement.json',dict(id=i,key=k,sha=v['sha'],fill=f))
    pin(OUT/'report.json',dict(n=5,programs=1,protocol=digest(OUT/'protocol.json'),stable_measurement=f is not None,
        supplement=digest(OUT/'supplement.json') if f is not None else None,
        single=sum(r['single'] for r in rows),matched=sum(r['match'] for r in rows),
        solid_counts=[r['solids'] for r in rows],evidence=[digest(OUT/('render%d.json'%j)) for j in range(5)]))
    state('completed',n=len(rows))


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('inputs')
                main()
            except Exception:
                state('attention_required')
                raise

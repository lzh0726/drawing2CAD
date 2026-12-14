"""Generate retrieval proposals using only ordered images and the disjoint, fixed train bank."""
import os,fcntl,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from bench_manifest import digest,read,publish,lines
from iter2_joint import pin,sha
from iter2_bank import visual,cp
from iter2_library import ix,admit,training_code
from iter11_pose import transform
from iter20_data import ROOT,OUT as DATA,N
import iter13_val as pose

OUT=ROOT/'neighbors'
PROTOCOL='a2c47936bb4714d9bdcc4c578e3c8ddda8dd36b6e18414744752ac321e53868f'


def state(phase,**extra):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**extra))


def inputs():
    r=read(DATA/'report.json')
    assert r['status']=='passed' and r['n']==N and not any(r['overlaps'].values())
    assert r['protocol']==digest(ROOT/'protocol.json')==PROTOCOL
    plan=read(ROOT/'protocol.json')
    assert plan['index']==digest(ix.ROOT/'index.json') and plan['pool']==digest(ix.PARENT)
    assert all(digest(Path(k))==v for k,v in plan['implementation'].items())
    assert r['images']==digest(DATA/'images.jsonl') and r['assets']==digest(DATA/'view_hashes.json')
    rows=lines(DATA/'images.jsonl')
    locked=read(DATA/'view_hashes.json')
    assert len(rows)==len(locked)==N and set(locked)=={x['id'] for x in rows}
    for x in rows:
        assert set(x)=={'id','images'} and len(x['images'])==8
        assert locked[x['id']]==[digest(Path(p)) for p in x['images']]
    assert not set(locked).intersection(t['id'] for t in lines(ix.PARENT))
    files=['iter20_neighbors','iter2_bank','iter2_library','iter2_index','iter2_rank','iter2_wire',
        'iter11_occt','iter11_pose','iter11_datum','iter13_val','center_probe']
    pin(OUT/'protocol.json',dict(data=digest(DATA/'report.json'),policy=PROTOCOL,
        scripts={k:digest(Path(k+'.py')) for k in files},scope='Retrieval only, no validation reference or score input.'))
    return rows


def retrieve(rows):
    pose.state=state
    original,rotated=OUT/'original',OUT/'rotated'
    state('original')
    if not (original/'admitted.json').exists():admit(rows,original)
    if not (rotated/'shortlist.json').exists():
        state('pose_search',n=0)
        proposals,count=pose.retrieve(rows,'pose_search')
        pin(rotated/'excluded.json',dict(total=count))
        pin(rotated/'shortlist.json',proposals)
    state('admit_rotated')
    if not (rotated/'admitted.json').exists():admit(rows,rotated)
    a,b=[read(d/'admitted.json')['neighbors'] for d in (original,rotated)]
    ids={v['id'] for v in rows}
    assert a.keys()==b.keys()==ids
    assert all(len(group)<=3 for table in (a,b) for group in table.values())
    assert all(0<=q['turn']<24 for group in b.values() for q in group)
    assert ids.isdisjoint(q['id'] for t in (a,b) for group in t.values() for q in group)
    pin(OUT/'admission.json',dict(protocol=digest(OUT/'protocol.json'),
        original=digest(original/'admitted.json'),rotated=digest(rotated/'admitted.json'),
        original_shortlist=digest(original/'shortlist.json'),rotated_shortlist=digest(rotated/'shortlist.json'),
        exact_rotated_excluded=read(rotated/'excluded.json')['total']))
    return a,b


def render(rows,a,b):
    bridge=cp.sandbox()
    state('render',n=0)
    lock=digest(OUT/'admission.json')
    def one(img):
        i=img['id']
        dest=OUT/'blind'/(i+'.json')
        if not dest.exists():
            old={'neighbor'+str(j):visual(bridge,img,training_code(q)) for j,q in enumerate(a[i])}
            seen={v['sha'] for v in old.values()}
            extra={}
            for j,q in enumerate(b[i]):
                code=training_code(q)
                k=q['turn']
                if not k and sha(code) in seen:continue
                candidate=transform(code,k) if k else code
                extra['extra'+str(j)]=dict(visual(bridge,img,candidate),turn=k,source=sha(code))
            pin(dest,dict(id=i,admission=lock,original=old,extra=extra))
        d=read(dest)
        assert d['admission']==lock and d['id']==i and len(d['original'])==len(a[i])
        for j,t in enumerate(a[i]):
            assert d['original']['neighbor'+str(j)]['sha']==sha(training_code(t))
        for name,v in d['extra'].items():
            q=b[i][int(name[5:])]
            source=training_code(q)
            assert v['source']==sha(source) and v['turn']==q['turn']
            assert v['sha']==sha(transform(source,q['turn']) if q['turn'] else source)
        return dict(id=i,sha=digest(dest),old=len(d['original']),added=len(d['extra']),
            old_valid=sum(bool(t['ok']) for t in d['original'].values()),
            extra_valid=sum(bool(t['ok']) for t in d['extra'].values()))
    result=[]
    with ThreadPoolExecutor(max_workers=12) as ex:
        for q in ex.map(one,rows):
            result.append(q)
            if len(result)%8==0:state('render',n=len(result))
    assert len(result)==N
    pin(OUT/'sealed.json',dict(rows=result,admission=lock))
    counts={k:sum(r[k] for r in result) for k in ('old','added','old_valid','extra_valid')}
    pin(OUT/'report.json',dict(n=N,counts=counts,protocol=digest(OUT/'protocol.json'),seal=digest(OUT/'sealed.json'),
        ready=sum(r['old_valid']>0 for r in result),status='completed'))


if __name__=='__main__':
    os.umask(0o077)
    os.nice(13)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('checking')
                rows=inputs()
                render(rows,*retrieve(rows))
                state('completed')
            except Exception:
                state('attention_required')
                raise

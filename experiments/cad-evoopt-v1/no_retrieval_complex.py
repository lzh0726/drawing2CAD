"""Evaluate multi-step profiles and crossing holes. No CAD bank or truth in prediction."""
import os
import sys
import fcntl
import subprocess
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path

import numpy as np
from bench_manifest import RUN,MAN,read,digest,lines,publish
from iter2_joint import pin,sha
from no_retrieval_fork import cp,measure
from no_retrieval_datum import targets,reframe
from no_retrieval_layers import propose as layers
from no_retrieval_carve import propose as carve
import no_retrieval_mass as mass

NR=RUN/'no_retrieval'
OUT=NR/'dev_complex64_v1'
SOURCE=NR/'dev_programs32_v1'


def make(row,grid,worker,parent):
    i=row['id']
    base=parent['pool']['C']
    start=parent['pool']['anchored'].copy()
    pool={'C':base,'anchored':start}
    span=cp.image_boxes(row['images'])[:,2:].max()
    low=grid.reshape(32,2,32,2,32,2).mean((1,3,5))
    def quality(item):
        v=mass.grid(worker,item,span/item['span'])
        return mass.overlap(v,low) if v is not None else None
    start['material']=quality(start)
    events={}
    for kind,propose in [('layers',layers),('carve',carve)]:
        for j,q in enumerate(propose(grid,4*np.sqrt(2.))):
            key=kind+str(j)
            info=events[key]=dict(status='invalid',axis=q['axis'],pre_fit=q['score'],sha=sha(q['code']))
            raw=measure(worker,row,q['code'],False)
            if raw is None or raw['span']<=0:continue
            info['status']='unaligned'
            ratio,dims,c=targets(base,raw)
            a=measure(worker,row,reframe(raw,ratio,c['anchor_span']))
            if a is None or not np.allclose(a['dimensions'],dims,rtol=1.e-4,atol=1.e-6):continue
            if not np.allclose(a['center'],c['anchor_span'],atol=max(dims)*1.e-5):continue
            a['material']=quality(a)
            pool[key]=a
            info['status']='valid'
    arms={'C':'C','anchored':'anchored'}
    for which in ('layers','carve','guarded','visual','material'):
        valid=[]
        for key,r in pool.items():
            if key in ('C','anchored'):continue
            if which in ('layers','carve') and not key.startswith(which):continue
            v=r['score']-start['score']
            s=r['reg']-start['reg']
            if r['material'] is None or start['material'] is None:continue
            m=r['material']-start['material']
            if which=='visual':
                if v>.01 and s>-.015:valid.append((v,key))
            elif which=='material':
                if m>.03:valid.append((m,key))
            elif s>-.020 and v>-.025 and m>.025 and v+.30*m>.018:
                valid.append((v+.30*m,key))
        arms[which]=max(valid,default=(0,'anchored'))[1]
    return dict(id=i,events=events,arms=arms,pool=pool)


def run():
    from no_retrieval_fit64 import predict
    rows=lines(MAN/'image_dev.jsonl')
    old=read(SOURCE/'sealed.json')
    assert old['protocol']==digest(SOURCE/'protocol.json') and read(SOURCE/'protocol.json')['retrieval'] is False
    assert {r['id'] for r in rows}==set(old['rows']) and len(rows)==60 and all(set(r)=={'id','images'} for r in rows)
    tests=read(NR/'solid_smoke_v1/summary.json')
    assert tests['n']==len(tests['tests'])==12 and all(r['ok'] for r in tests['tests'])
    assert all(digest(Path(f))==h for f,h in tests['scripts'].items())
    fields,weights=predict(rows)
    assert np.isfinite(fields).all() and fields.shape==(60,64,64,64)
    mass.OUT=OUT
    worker=mass.sandbox()
    pin(OUT/'protocol.json',dict(retrieval=False,dataset='Dev-Evolve 60',manifest=digest(MAN/'image_dev.jsonl'),
        base=digest(SOURCE/'sealed.json'),weights=weights,tests=digest(NR/'solid_smoke_v1/summary.json'),
        scripts={f:digest(Path(f)) for f in ('no_retrieval_complex.py','no_retrieval_fit64.py','no_retrieval_mass.py',
               'no_retrieval_layers.py','no_retrieval_carve.py','no_retrieval_extrude.py','no_retrieval_audit.py')},
        selection='same as 32/64 single and double profiles, fixed 32-cubed overlap and preservation gates',
        primary='guarded relative to anchored, mean Norm +.010 without raw loss or validity loss. No timeout.'))
    protocol=digest(OUT/'protocol.json')
    def one(j):
        row=rows[j]
        i=row['id']
        f=OUT/'blind'/(i+'.json')
        if not f.exists():
            path=SOURCE/'blind'/f.name
            assert digest(path)==old['rows'][i]
            rec=make(row,fields[j],worker,read(path))
            pin(f,dict(protocol=protocol,**rec))
        assert read(f)['protocol']==protocol
        return i,digest(f)
    hashes={}
    with ThreadPoolExecutor(8) as ex:
        for fut in as_completed([ex.submit(one,j) for j in range(60)]):
            k,h=fut.result()
            hashes[k]=h
            publish(OUT/'progress.json',dict(phase='predict',pid=os.getpid(),n=len(hashes)))
    pin(OUT/'sealed.json',dict(protocol=protocol,rows=hashes))


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    OUT.mkdir(exist_ok=True,parents=True)
    if sys.argv[1:]==['score']:
        from no_retrieval_audit import audit
        audit(OUT)
    else:
        with (OUT/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (OUT/'sealed.json').exists():run()
            subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'score'],check=True)

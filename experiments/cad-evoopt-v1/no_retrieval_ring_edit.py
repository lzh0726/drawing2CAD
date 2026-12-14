"""Image-only interventions on circular features, using no program other than the incumbent."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
from itertools import combinations
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from bench_manifest import MAN, RUN, read, digest, publish, lines
from iter2_joint import pin, sha
from iter2_rank import target
from no_retrieval_fork import OUT as SOURCE, cp, measure
from no_retrieval_datum import OUT as PRIOR, targets, reframe
from no_retrieval_rings import detect
from size_slots import dimensions, prescribe


OUT=RUN/'no_retrieval/dev_ring_v1'


def openings(rings):
    """A paired rim is a possible bore, shoulder or boss, never a depth label."""
    for a,b in combinations(rings,2):
        axis=a['axis']
        if b['axis']!=axis or min(a['confidence'],b['confidence'])<.72 or max(a['confidence'],b['confidence'])<.85:
            continue
        x,y=np.array(a['center']),np.array(b['center'])
        r,s=a['radius'],b['radius']
        if abs(x[axis]-y[axis])<3 or np.linalg.norm(np.delete(x-y,axis))>2.3:continue
        if abs(r-s)>max(2,.04*max(r,s)):continue
        yield axis,(x+y)/2,(r+s)/2,abs(x[axis]-y[axis])


def cut(record,axis,center,r,h,unit):
    cen=np.array(record['center'])+unit*center
    start=cen.copy()
    start[axis]-=unit*(h/2+1.2)
    vec=[0,0,0]
    vec[axis]=1
    return (record['code']+'\nimport cadquery as cq\n'
        'body = result.val() if isinstance(result, cq.Workplane) else result\n'
        f'probe = cq.Solid.makeCylinder({float(unit*r)!r}, {float(unit*(h+2.4))!r}, {tuple(start.tolist())!r}, {tuple(vec)!r})\n'
        'result = body.cut(probe)\n')


def proposals(rings,record,unit):
    code=record['code']
    for j,(_,value,name) in enumerate(dimensions(code)):
        if value<=0:continue
        name=name.lower()
        if 'diam' in name or name in ('d','od','id'):factor=2
        elif 'radius' in name or name in ('r','ro','ri'):factor=1
        else:continue
        options=sorted((abs(np.log(r['radius']*factor*unit/value)),r['radius']*factor*unit)
            for r in rings if r['confidence']>=.85)
        for distance,new in [o for o in options if .012<o[0]<.45][:2]:
            yield 'radius',prescribe(code,{j:new})
    for axis,center,r,h in openings(rings):
        dims=np.array(record['dimensions'])/unit
        if min(np.delete(dims/2-abs(center),axis))<r+.6 or abs(center[axis])+h/2>dims[axis]/2+6:continue
        yield 'bore',cut(record,axis,center,r,h,unit)


def run():
    sources={}
    for parent in (PRIOR,SOURCE):
        m=read(parent/'protocol.json')
        assert m['retrieval'] is False and read(parent/'sealed.json')['protocol']==digest(parent/'protocol.json')
        sources[parent]=read(parent/'sealed.json')['rows']
    rows=lines(MAN/'image_dev.jsonl')
    assert len(rows)==60 and {r['id'] for r in rows}==sources[SOURCE].keys()==sources[PRIOR].keys()
    cp.OUT=OUT
    bridge=cp.sandbox()
    pin(OUT/'protocol.json',dict(retrieval=False,dataset='Dev-Evolve 60',budget=12,primary='guarded vs anchored',
        sources=[digest(folder/'sealed.json') for folder in (PRIOR,SOURCE)],manifest=digest(MAN/'image_dev.jsonl'),
        scripts={s:digest(Path(s)) for s in ('no_retrieval_rings.py','no_retrieval_ring_edit.py','size_slots.py',
                  'no_retrieval_fork.py','no_retrieval_datum.py','no_retrieval_audit.py')},
        decision='Re-render all interventions, reject invalid or large global changes. Same scorer after seal.'))
    protocol=digest(OUT/'protocol.json')
    def source(folder,i):
        f=folder/'blind'/(i+'.json')
        assert digest(f)==sources[folder][i]
        return read(f)
    def one(row):
        i=row['id']
        dest=OUT/'blind'/(i+'.json')
        if not dest.exists():
            fork=source(SOURCE,i)
            datum=source(PRIOR,i)
            current=fork['pool'][fork['arms']['guarded']]
            base=fork['pool']['C']
            assert current['sha']==sha(current['code'])
            anchor=datum['pool'][datum['arms']['guarded']]
            pool=dict(C=base,anchored=anchor)
            unit=current['span']/float(target(tuple(row['images']))[0][:,2:].max())
            rings=detect(np.stack([cv2.imread(f,cv2.IMREAD_GRAYSCALE) for f in row['images']]))
            seen={current['sha']}
            accept=[]
            events=[]
            for kind,code in proposals(rings,current,unit):
                if len(events)>=12:break
                if sha(code) in seen:continue
                seen.add(sha(code))
                key=kind+str(len(events))
                events.append(key)
                trial=measure(bridge,row,code)
                if not trial:continue
                if abs(trial['fill']-current['fill'])<1e-6 and abs(trial['score']-current['score'])<1e-5:continue
                if not .88<=trial['span']/current['span']<=1.12:continue
                ratio,expected,dst=targets(base,trial)
                corrected=reframe(trial,ratio,dst['anchor_span'])
                aligned=measure(bridge,row,corrected) if trial['code']!=corrected else trial
                if not aligned or not np.allclose(aligned['dimensions'],expected,rtol=1e-4):continue
                pool[key]=aligned
                if (aligned['score']>current['score']+.004 and aligned['reg']>=current['reg']-.008
                    and abs(aligned['fill']-current['fill'])<.28):
                    accept.append(key)
            def pick(prefix):
                choices=[k for k in accept if k.startswith(prefix)]
                return max(choices,key=lambda k:pool[k]['score'],default='anchored')
            arms=dict(C='C',anchored='anchored',radius=pick('radius'),bore=pick('bore'),guarded=pick(''))
            pin(dest,dict(id=i,protocol=protocol,pool=pool,arms=arms,rings=rings,events=events))
        assert read(dest)['protocol']==protocol
        return i,digest(dest)
    marker={}
    with ThreadPoolExecutor(7) as ex:
        for f in as_completed([ex.submit(one,r) for r in rows]):
            i,h=f.result()
            marker[i]=h
            publish(OUT/'progress.json',dict(phase='predict',n=len(marker)))
    pin(OUT/'sealed.json',dict(protocol=protocol,rows=marker))


if __name__=='__main__':
    os.umask(0o077)
    assert __debug__
    OUT.mkdir(parents=True,exist_ok=True)
    if sys.argv[1:]==['score']:
        from no_retrieval_audit import audit
        audit(OUT)
    else:
        with (OUT/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (OUT/'sealed.json').exists():run()
            subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'score'],check=True)

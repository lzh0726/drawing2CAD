"""Prismatic extrusion pilot using the train library only. Never read development or validation examples."""
import fcntl,os,time
from pathlib import Path
import cv2
import numpy as np
from bench_manifest import RUN,digest,read,publish
from iter2_joint import pin
from iter5_voxel import population,meshes,TRI,POOL
from iter27_planes import estimate,SCREEN

OUT=RUN/'iteration2/plane_train'
N=64
CUT=.35
cv2.setNumThreads(1)


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def identify(blob):
    if not blob or len(blob)<=84 or len(blob)!=84+50*int.from_bytes(blob[80:84],'little'):return
    p=np.frombuffer(blob,dtype=TRI,offset=84)['points'].astype('float64')
    v=p.reshape(-1,3)
    dims=np.ptp(v,axis=0)
    if not np.isfinite(v).all() or dims.min()<=1.e-5*dims.max():return
    a,b,c=p.transpose(1,0,2)
    normal=np.cross(b-a,c-a)
    area=np.linalg.norm(normal,axis=1)
    if area.sum()==0:return
    unit=abs(normal)/area.clip(1.e-30)[:,None]
    slope=((unit>1.e-5)&(unit<1-1.e-5)).T@area/area.sum()
    q=(v-v.min(0))/dims
    axes=[]
    for j in range(3):
        t=q[:,j]
        if slope[j]>1.e-6 or np.any((t>1.e-5)&(t<1-1.e-5)):continue
        uv=np.rint(np.delete(q,j,axis=1)*1.e5).astype(int)
        if set(map(tuple,uv[t<.5]))==set(map(tuple,uv[t>.5])):axes.append(j)
    if len(axes)==1:key='prism'
    elif not axes and min(slope)>=.01:key='complex'
    else:return
    scale=max(np.ptp(v@m.T,axis=0).max() for m in SCREEN)
    return key,dict(axis=axes[0] if axes else None,ratios=(dims/scale).tolist())


def benchmark():
    items,train,held=population()
    assert not set(train).intersection(held)
    pin(OUT/'protocol.json',dict(n=N,source=digest(POOL),seed=42,draw='First qualifying in 2048 training library positions',
        files={p:digest(Path(p)) for p in ['iter27_pilot.py','iter27_planes.py','camera_symmetry.py','iter5_voxel.py']},
        scope='Prisms with unique axis; negatives have >=1% oblique surface area on every axis. Balanced, not prevalence.',
        rule='Blind maximum confidence; accept >=.35. Require >=32 correct axes, >=90% axis precision, <=6 negatives, median thickness error <=5% and better than mixed camera control.'))
    state('select')
    sample={'prism':[],'complex':[]}
    for i,blob in meshes(items,train[:2048]):
        result=identify(blob)
        if result:
            key,v=result
            sample[key].append((int(i),v))
    order={int(i):n for n,i in enumerate(train[:2048])}
    groups={k:sorted(v,key=lambda t:order[t[0]])[:N] for k,v in sample.items()}
    assert all(len(g)==N for g in groups.values())
    indices=sorted(i for g in groups.values() for i,t in g)
    assert len(set(indices))==2*N and set(indices)<=set(train)
    pin(OUT/'sample.json',dict(groups=groups,hashes={i:[digest(Path(p)) for p in items[i]['images']] for i in indices}))
    predictions={}
    for i in indices:
        gray=np.stack([cv2.imread(p,cv2.IMREAD_GRAYSCALE) for p in items[i]['images']])
        fg=gray<232
        span=max(int(np.ptp(t)+1) for m in fg for t in np.where(m))
        p=estimate(gray)
        null=estimate(gray[[6,2,3,7,1,4,5,0]])
        predictions[i]=dict(**p,ratio=2*p['half_px']/span,mixed=null)
        if len(predictions)%16==0:state('blind',len(predictions))
    pin(OUT/'predictions.json',predictions)
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),sample=digest(OUT/'sample.json'),
                                predictions=digest(OUT/'predictions.json')))
    def rate(group,control):
        good=wrong=accepted=0
        errors=[]
        conf=[]
        for i,v in groups[group]:
            p=predictions[i]
            if control:p=p['mixed']
            conf.append(p['confidence'])
            if p['confidence']<CUT:continue
            accepted+=1
            if p['axis']!=v['axis']:wrong+=1
            else:
                good+=1
                errors.append(abs(predictions[i]['ratio']/v['ratios'][v['axis']]-1) if not control else None)
        return dict(n=N,accepted=accepted,correct_axis=good,wrong_axis=wrong,
            median_confidence=float(np.median(conf)),precision=good/max(1,accepted),
            thickness_median=float(np.median(errors)) if good and not control else None,
            within5=sum(e<=.05 for e in errors) if not control else None)
    pos,neg=rate('prism',False),rate('complex',False)
    shuffled=rate('prism',True)
    passed=pos['correct_axis']>=32 and pos['precision']>=.90 and neg['accepted']<=6 and pos['thickness_median']<=.05 and pos['correct_axis']>shuffled['correct_axis']
    pin(OUT/'report.json',dict(n=2*N,status='completed',passed=passed,prism=pos,negative=neg,
        shuffled=shuffled,eligible={k:len(v) for k,v in sample.items()},seal=digest(OUT/'sealed.json')))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            benchmark()
            state('completed',N*2)
        except Exception:
            state('attention_required')
            raise

"""Depth-interval overlap on official train meshes. Never used as reported CAD scores."""
from pathlib import Path
import fcntl
import os
import numpy as np
from numba import njit
from bench_manifest import RUN, digest, read, publish
import iter5_voxel as pilot
from iter5_voxel import pin, TRI, NORM

OUT=RUN/'iteration2/interval_train_check'
N=96


@njit(nogil=True)
def events(t,side):
    # Linked lists of depth crossings on pixel-centered parallel rays.
    heads=np.full(side*side,-1,np.int32)
    links=np.empty(side*side*6,np.int32)
    depths=np.empty(len(links),np.float64)
    n=0
    for tri in t:
        a,b,c=tri[0],tri[1],tri[2]
        dx,dy=b[0]-a[0],b[1]-a[1]
        ex,ey=c[0]-a[0],c[1]-a[1]
        det=dx*ey-dy*ex
        if abs(det)<1.e-14:continue
        for i in range(max(0,int(min(a[0],b[0],c[0]))),min(side,int(max(a[0],b[0],c[0]))+1)):
            for j in range(max(0,int(min(a[1],b[1],c[1]))),min(side,int(max(a[1],b[1],c[1]))+1)):
                x=i+.50001231-a[0]
                y=j+.49997139-a[1]
                u=(x*ey-y*ex)/det
                w=(dx*y-dy*x)/det
                if u>=0 and w>=0 and u+w<=1:
                    z=a[2]+u*(b[2]-a[2])+w*(c[2]-a[2])
                    if n==len(depths):
                        depths=np.concatenate((depths,np.empty(len(depths),np.float64)))
                        links=np.concatenate((links,np.empty(len(links),np.int32)))
                    k=i*side+j
                    depths[n]=z
                    links[n]=heads[k]
                    heads[k]=n
                    n+=1
    return heads,links,depths


@njit(nogil=True)
def sweep(a,b,side):
    ha,la,da=events(a,side)
    hb,lb,db=events(b,side)
    area=0.
    odd=0
    for k in range(len(ha)):
        if ha[k]<0 or hb[k]<0:continue
        x,y=ha[k],hb[k]
        prev=0.
        inside=0
        local=0.
        # Each crossing toggles the corresponding solid. Sort along the ray.
        left=[]
        right=[]
        while x>=0:
            left.append(da[x])
            x=la[x]
        while y>=0:
            right.append(db[y])
            y=lb[y]
        if len(left)%2 or len(right)%2:
            odd+=1
            continue
        left.sort()
        right.sort()
        i=j=0
        while i<len(left) and j<len(right):
            if left[i]<right[j]:
                z=left[i]
                i+=1
                flag=1
            else:
                z=right[j]
                j+=1
                flag=2
            if inside==3:local+=z-prev
            inside=inside^flag
            prev=z
        area+=local
    return area,odd


def shape(v):
    lo=v.min((0,1));hi=v.max((0,1))
    box=(hi+lo)/2
    q=v-box
    a,b,c=q.transpose(1,0,2)
    w=np.einsum('ij,ij->i',a,np.cross(b,c))
    volume=abs(w.sum())/6
    assert volume>0
    w=w/w.sum()
    total=q.sum(1)
    center=w@total/4
    moments=np.concatenate((q,total[:,None]),axis=1)
    cov=np.einsum('t,tki,tkj->ij',w,moments,moments)/20-np.outer(center,center)
    inertia=volume*(np.eye(3)*np.trace(cov)-cov)
    eig,axes=np.linalg.eigh(inertia)
    sf=np.sqrt(np.abs(eig).sum()/volume)
    norm=(q-center)/sf
    return (v,volume),(q,volume),(norm,volume/sf**3),(norm@axes,volume/sf**3)


def geom(raw):
    assert 84<len(raw)==84+50*int.from_bytes(raw[80:84],'little')
    return shape(np.frombuffer(raw,dtype=TRI,offset=84)['points'].astype('float64'))


def iou(x,y,side=N):
    a,v=x
    b,w=y
    lo=np.maximum(a.min((0,1)),b.min((0,1)))
    hi=np.minimum(a.max((0,1)),b.max((0,1)))
    dims=hi-lo
    if dims.min()<=1.e-10:return 0.,0
    # Follow the narrowest direction in depth, with continuous entry/exit distances.
    axes=np.argsort(-dims)
    s=dims[axes]
    factors=np.array([side/s[0],side/s[1],1.])
    def project(t):return np.ascontiguousarray((t-lo)[:,:,axes]*factors)
    length,odd=sweep(project(a),project(b),side)
    overlap=min(v,w,length*s[0]*s[1]/side**2)
    return float(overlap/(v+w-overlap)),odd


def poses(a,b):
    results=[iou(a[i],b[i]) for i in range(3)]
    for signs in [(1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1)]:
        results.append(iou((a[3][0]*signs,a[3][1]),b[3]))
    return dict(scores=[s for s,o in results],odd_max=max(o for s,o in results))


def sanity():
    corners=np.array([[i,j,k] for i in (0,1) for j in (0,1) for k in (0,1)],float)
    faces=np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]])
    t=corners[faces]*[2,.0002,5]
    a=shape(t)
    for d,expected in [([0,0,0],1.),([0,.0001,0],1/3),([1,0,0],1/3),([0,0,6],0.)]:
        b=shape(t+d)
        assert abs(iou(a[0],b[0])[0]-expected)<1.e-8 and abs(iou(a[1],b[1])[0]-1.)<1.e-8
    assert abs(iou(a[0],shape(t*[1,.5,1])[0])[0]-.5)<1.e-7
    assert iou(a[0],shape(t+2)[0])[0]==0.


def predict():
    sanity()
    items,train,hold=pilot.population()
    report=read(pilot.OUT/'protocol.json')
    jobs=report['jobs']
    unique={i for pair in jobs for i in pair}
    assert len(jobs)==120 and unique<=set(train) and not unique.intersection(hold)
    pin(OUT/'protocol.json',dict(stage='geometry proxy screening',script=digest(Path(__file__)),
          jobs=digest(pilot.OUT/'protocol.json'),n=N,pose='world, bbox translation, inertia-scale, four principal signs',
          diagnostic='first 20 queries',confirmation='last 20 queries',gate=pilot.GATE))
    if not (OUT/'sealed.json').is_file():
        # Cache only triangle arrays and decode at most one pair of full poses at a time.
        blobs=dict(pilot.meshes(items,unique))
        for k,(i,j) in enumerate(jobs):
            dst=OUT/'blind'/f'{k}.json'
            if dst.exists():continue
            result=poses(geom(blobs[j]),geom(blobs[i]))
            assert len(result['scores'])==7 and all(0<=s<=1.000001 for s in result['scores'])
            pin(dst,result)
        pin(OUT/'sealed.json',[read(OUT/'blind'/f'{k}.json') for k in range(len(jobs))])


def compare():
    p=read(pilot.OUT/'report.json')
    assert p['protocol']==digest(pilot.OUT/'protocol.json')==read(OUT/'protocol.json')['jobs']
    assert p['surrogate']==digest(pilot.OUT/'surrogate.json')
    pairs=read(pilot.OUT/'protocol.json')['jobs']
    truth=np.array([read(pilot.OUT/'scores'/f'{i}_{j}.json')[NORM] for i,j in pairs])
    vox=np.array(read(pilot.OUT/'surrogate.json')).max(1)
    rays=read(OUT/'sealed.json')
    estimate=np.array([max(x['scores']) for x in rays])
    assert len(rays)==len(truth)==len(vox)==120
    def arm(x,y):
        diff=lambda z:z.reshape(-1,3)[:,[0,0,1]]-z.reshape(-1,3)[:,[1,2,2]]
        m=abs(diff(y))>=pilot.GATE['margin']
        return dict(mae=float(np.abs(x-y).mean()),correlation=float(np.corrcoef(x,y)[0,1]),
               ordered=float((diff(x)[m]*diff(y)[m]>0).mean()),meaningful_pairs=int(m.sum()),
               top1=float(y.reshape(-1,3)[np.arange(len(y)//3),x.reshape(-1,3).argmax(1)].mean()))
    stats={}
    for name,s in [('all',slice(None)),('diagnostic',slice(60)),('confirmation',slice(60,None))]:
        stats[name]=dict(vox=arm(vox[s],truth[s]),interval=arm(estimate[s],truth[s]))
    check=stats['confirmation']['interval']
    g=pilot.GATE
    passed=check['mae']<=g['mae'] and check['correlation']>=g['correlation'] and check['ordered']>=g['ordered'] and check['meaningful_pairs']>=20
    publish(OUT/'report.json',dict(n=120,statistics=stats,odd_ray_max=max(x['odd_max'] for x in rays),
        passed=passed,gate=g,seal=digest(OUT/'sealed.json'),protocol=digest(OUT/'protocol.json')))


if __name__=='__main__':
    os.umask(0o077)
    os.nice(10)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            predict()
            if (pilot.OUT/'report.json').is_file():compare()

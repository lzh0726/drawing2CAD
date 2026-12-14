"""Build paired high-resolution data only from the established auxiliary TRAIN subset."""
import fcntl
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import os
from pathlib import Path
import time
import cv2
import numpy as np
from numba import njit
from bench_manifest import RUN,SIM,read,digest,publish,lines
from iter2_joint import pin
from iter5_voxel import meshes,TRI
from iter5_interval import events
from iter27_planes import SCREEN

ROOT=RUN/'no_retrieval/material64_v1'
CACHE=Path('/data/lzh/cache/cad_evoopt_v1/no_retrieval/material64_v1')
N=64
STEP=256*np.sqrt(2.)/N
cv2.setNumThreads(1)


def image(row,training=False):
    im=[]
    bounds=[]
    for name in row['images']:
        p=Path(name).resolve()
        if training:assert p.is_relative_to('/data/lzh/cache/sim_sft_v1/pool_assets')
        else:assert p.is_relative_to('/data/lzh') and 'holdout' not in p.parts
        v=cv2.imread(str(p),cv2.IMREAD_COLOR)
        assert v.shape==(256,256,3)
        gray=cv2.cvtColor(v,cv2.COLOR_BGR2GRAY)
        mask=cv2.inRange(v,(0,0,0),(232,232,232))
        x,y,w,h=cv2.boundingRect(mask)
        assert min(w,h)>0
        bounds.append([[x-128,y-128],[x+w-128,y+h-128]])
        im.append(np.stack([cv2.resize(t,(N,N),interpolation=cv2.INTER_AREA)
                           for t in (mask,255-gray,cv2.Canny(gray,40,100))]))
    assert len(im)==8
    return np.stack(im,axis=1),np.array(bounds)


@njit(nogil=True)
def rays(tri,sub):
    m=N*sub
    heads,links,depths=events(tri,m)
    v=np.zeros((N,N,N),np.float32)
    odd=0
    for idx in range(len(heads)):
        j=heads[idx]
        if j<0:continue
        z=[]
        while j>=0:
            z.append(depths[j])
            j=links[j]
        if len(z)%2:
            odd+=1
            continue
        z.sort()
        x,y=idx//m//sub,idx%m//sub
        for a in range(0,len(z),2):
            lo,hi=z[a],z[a+1]
            for k in range(max(0,int(lo)),min(N,int(hi)+1)):
                v[x,y,k]+=min(k+1.,hi)-max(float(k),lo)
    return v/(sub*sub),odd


def occupancy(t,sub):
    order=np.argsort(-np.ptp(t.reshape(-1,3),axis=0))
    a=t[:,:,order]/STEP+N/2
    a[:,:,:2]*=sub
    v,odd=rays(np.ascontiguousarray(a),sub)
    return np.ascontiguousarray(v.transpose(np.argsort(order))),odd


def label(raw,obs):
    if not raw or len(raw)<=84 or len(raw)!=84+50*int.from_bytes(raw[80:84],'little'):return
    v=np.frombuffer(raw,dtype=TRI,offset=84)['points'].astype(float)
    if not np.isfinite(v).all():return
    v-=(v.max((0,1))+v.min((0,1)))/2
    xy=np.einsum('vi,aki->avk',v.reshape(-1,3),SCREEN,optimize=False)
    edges=np.stack([xy.min(1),xy.max(1)],1)
    if not edges.any():return
    scale=(obs*edges).sum()/np.square(edges).sum()
    err=float(abs(obs-scale*edges).max())
    v*=scale
    if err>4 or abs(v).max()>STEP*N/2:return
    a,b,c=v.transpose(1,0,2)
    vol=abs(np.sum(np.cross(a,b)*c))/(6*STEP**3)
    if not vol>0:return
    for sub in (2,4,8):
        grid,odd=occupancy(v,sub)
        diff=float(abs(grid.sum()/vol-1))
        if diff<=.045 and odd/(N*sub)**2<.004 and grid.max()>.002:
            return np.rint(255*np.clip(grid,0.,1.)).astype('uint8'),err,diff,sub
    return


def state(phase,**kw):
    publish(ROOT/'prepare_state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),**kw))


def run():
    start=time.time()
    original=RUN/'no_retrieval/material32_v2'
    prep=read(original/'protocol.json')
    assert digest(original/'protocol.json')==read(original/'summary.json')['protocol']
    split=RUN/'iteration2/learned_material_v2/split.json'
    index=SIM/'retrieval/pool20k.jsonl'
    assert digest(split)==prep['split'] and digest(index)==prep['dataset']
    audit=read(SIM/'split_audit.json')
    assert audit['status']=='passed' and not any(audit['intersections'].values())
    assert prep['split_receipt']==digest(SIM/'split_audit.json') and digest(SIM/'pool_candidates.jsonl')==audit['pool_candidates_sha256']
    rows=lines(index)
    s=read(split)
    ids=s['train']+s['check']
    assert len(set(ids))==len(ids)==9640 and len(s['check'])==384 and len({p['id'] for p in rows})==20000
    pos={k:i for i,k in enumerate(ids)}
    pin(ROOT/'dataset_protocol.json',dict(seed=42,source=digest(split),index=digest(index),audit=digest(SIM/'split_audit.json'),
        n=len(ids),dimension=N,step=STEP,recipe='all 256px foreground bounds, max 4 px error, <=4.5% mesh mass error; exact input, mesh and grid duplicates removed from training against check',
        code={f:digest(Path(f)) for f in ('no_retrieval_data64.py','iter5_voxel.py','iter5_interval.py','iter27_planes.py')}))
    state('start')
    t=np.array([[[0,0,0],[1,0,0],[1,1,0]]],float)
    assert occupancy(t,2)[0].shape==(N,N,N)
    x=np.zeros((len(ids),3,8,N,N),np.uint8)
    y=np.zeros((len(ids),N,N,N),np.uint8)
    def work(k,raw):
        j=pos[k]
        v,obs=image(rows[k],True)
        g=label(raw,obs)
        if g is None:return j,None
        y[j],err,diff,sub=g
        x[j]=v
        hashes=[hashlib.sha256(z).hexdigest() for z in (v,raw,y[j])]
        return j,(err,diff,sub,hashes)
    info={}
    with ThreadPoolExecutor(10) as ex:
        futures=[ex.submit(work,k,raw) for k,raw in meshes(rows,ids)]
        for n,job in enumerate(as_completed(futures),1):
            j,rec=job.result()
            assert j not in info
            info[j]=rec
            if n%200==0:state('register',n=n,total=len(ids),accepted=sum(z is not None for z in info.values()))
    assert len(info)==len(ids)
    check=[j for j in range(9256,len(ids)) if info[j]]
    train=[j for j in range(9256) if info[j]]
    overlaps=[]
    exclude=set()
    for k in range(3):
        block={info[j][3][k] for j in check}
        same={j for j in train if info[j][3][k] in block}
        overlaps.append(len(same))
        exclude.update(same)
    train=[j for j in train if j not in exclude]
    assert len(check)>=340 and len(train)>8500
    assert all({info[j][3][k] for j in train}.isdisjoint({info[j][3][k] for j in check}) for k in range(3))
    state('write',train=len(train),check=len(check))
    hashes={}
    for name,data in [('images',x),('fields',y)]:
        tmp=CACHE/(name+'.pending')
        path=CACHE/(name+'.npy')
        with tmp.open('wb') as f:np.save(f,data)
        hashes[name]=digest(tmp)
        if path.exists():
            assert digest(path)==hashes[name]
            tmp.unlink()
        else:tmp.replace(path)
    pin(ROOT/'indices.json',dict(train=train,check=check,excluded=sorted(exclude),invalid=sorted(j for j in info if not info[j])))
    pin(ROOT/'dataset.json',dict(train=len(train),check=len(check),excluded_train=len(exclude),overlap_image_stl_grid=overlaps,
        invalid_train=sum(info[j] is None for j in range(9256)),invalid_check=384-len(check),
        p50_p95_max_pixel_and_volume=np.quantile([info[j][:2] for j in train+check],[.5,.95,1],axis=0).tolist(),
        hashes=hashes,indices=digest(ROOT/'indices.json'),protocol=digest(ROOT/'dataset_protocol.json'),seconds=time.time()-start))
    state('ready')


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    ROOT.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    with (ROOT/'prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (ROOT/'dataset.json').exists():run()

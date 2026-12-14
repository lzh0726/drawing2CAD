"""First-hit labels computed only on the 9223 verified training meshes."""
import fcntl,os,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from numba import njit
from bench_manifest import RUN,SIM,digest,read,lines,publish
from iter2_joint import pin
from iter5_voxel import meshes,TRI
from iter27_planes import D,SCREEN
from no_retrieval_data64 import ROOT,CACHE,image,STEP

OUT=RUN/'no_retrieval/first_depth_v1'
STORE=CACHE.parent/'first_depth_v1'
DEPTH=STORE/'train_depth.npy'
# 1..64 increasing towards the camera, 0 = background. Width 8 screen pixels.
FORWARD=D/np.sqrt(3.)
RANGE=256.


@njit(nogil=True)
def closest(t):
    z=np.full((64,64),-1.e5,np.float64)
    for tri in t:
        a,b,c=tri[0],tri[1],tri[2]
        dx,dy=b[0]-a[0],b[1]-a[1]
        ex,ey=c[0]-a[0],c[1]-a[1]
        det=dx*ey-dy*ex
        if abs(det)<1.e-13:continue
        for i in range(max(0,int(min(a[1],b[1],c[1]))),min(64,int(max(a[1],b[1],c[1]))+1)):
            y=i+.5-a[1]
            for j in range(max(0,int(min(a[0],b[0],c[0]))),min(64,int(max(a[0],b[0],c[0]))+1)):
                x=j+.5-a[0]
                u=(x*ey-y*ex)/det
                w=(dx*y-dy*x)/det
                if u>=-1.e-9 and w>=-1.e-9 and u+w<=1.+1.e-9:
                    z[i,j]=max(z[i,j],a[2]+u*(b[2]-a[2])+w*(c[2]-a[2]))
    return z


def render(t):
    results=[]
    for f,cam in zip(FORWARD,SCREEN):
        uvz=t@np.vstack([cam,f]).T
        uvz[:,:,:2]=uvz[:,:,:2]/4.+32.
        results.append(closest(uvz))
    return np.stack(results)


def encode(z):
    return np.where(z< -1.e4,0,np.clip(np.floor((z+RANGE)/8.)+1,1,64)).astype(np.uint8)


def check():
    from camera_symmetry import ORIENTATIONS
    center=np.array([12.1,-16.8,5.2])
    half=np.array([81.,43.,9.21])
    v=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])*half+center
    faces=[]
    for axis in (1,2,4):
        for side in (0,axis):
            a,b,c,d=[i for i in range(8) if i&axis==side]
            faces.extend([[a,b,d],[a,c,d]])
    t=v[faces]
    depth=render(t)
    xy=np.indices((64,64))[::-1].transpose(1,2,0)*4-126
    for cam,axis,h in zip(SCREEN,FORWARD,depth):
        u=(center-xy@cam)/axis
        near=(u+half/abs(axis)).min(-1)
        far=(u-half/abs(axis)).max(-1)
        np.testing.assert_allclose(h,np.where(near>=far,near,-1.e5),atol=1.e-6)
    for turns,mx,mz,index in ORIENTATIONS:
        c=t.copy()
        if mx:c[:,:,0]*=-1
        if mz:c[:,:,2]*=-1
        for _ in range(turns//90):c[:,:,:2]=c[:,:,[1,0]]*[-1,1]
        expected=depth[index,::(-1 if mz else 1),::(-1 if mx else 1)]
        np.testing.assert_allclose(render(c),expected,atol=1.e-6)
    assert encode(depth).max()<=64


def run():
    check()
    src=read(ROOT/'dataset_protocol.json')
    data=read(ROOT/'dataset.json')
    assert digest(ROOT/'dataset_protocol.json')==data['protocol'] and digest(ROOT/'indices.json')==data['indices']
    split=RUN/'iteration2/learned_material_v2/split.json'
    pool=SIM/'retrieval/pool20k.jsonl'
    assert src['source']==digest(split) and src['index']==digest(pool)
    assert digest(SIM/'split_audit.json')==src['audit'] and read(SIM/'split_audit.json')['status']=='passed'
    assert all(digest(Path(p))==h for p,h in src['code'].items())
    train=read(split)['train']
    idx=read(ROOT/'indices.json')['train']
    assert len(train)==9256 and len(idx)==9223 and min(idx)>=0 and max(idx)<len(train)
    pos={int(train[j]):j for j in idx}
    assert len(pos)==len(idx)
    rows=lines(pool)
    pin(OUT/'protocol.json',dict(source=digest(ROOT/'dataset.json'),n=len(pos),code=digest(Path(__file__)),
        split='material64 training only; no check depth labels',grid='8 cameras, 64x64 pixels, 64 signed front bins width 8, plus zero for no intersection',
        tests='analytic offset box and all 16 augmentation correspondences. Require mean raster mask IoU > .97, 1st percentile > .90.'))
    start=time.time()
    def state(n):publish(OUT/'progress.json',dict(phase='train_depth',n=n,pid=os.getpid(),elapsed=time.time()-start))
    state(0)
    out=np.zeros((len(train),8,64,64),np.uint8)
    x=np.load(CACHE/'images.npy',mmap_mode='r',allow_pickle=False)
    def work(i,raw):
        j=pos[i]
        im,obs=image(rows[i],True)
        assert np.array_equal(x[j],im)
        t=np.frombuffer(raw,dtype=TRI,offset=84)['points'].astype(float)
        t-=(t.max((0,1))+t.min((0,1)))/2
        uv=np.einsum('vi,aki->avk',t.reshape(-1,3),SCREEN)
        edges=np.stack([uv.min(1),uv.max(1)],1)
        scale=(obs*edges).sum()/np.square(edges).sum()
        assert abs(obs-scale*edges).max()<=4.
        z=render(t*scale)
        v=z[z>-1.e4]
        assert len(v)>0 and np.isfinite(v).all()
        out[j]=encode(z)
        a=im[0]>=128
        b=out[j]>0
        iou=(a&b).sum()/(a|b).sum()
        return j,float(iou),int((abs(v)>=RANGE).sum())
    stats={}
    with ThreadPoolExecutor(8) as pool:
        for job in as_completed([pool.submit(work,i,raw) for i,raw in meshes(rows,pos)]):
            j,iou,truncated=job.result()
            assert j not in stats
            stats[j]=(iou,truncated)
            if len(stats)%200==0:state(len(stats))
    assert set(stats)==set(idx)
    ious,tail=np.array(list(stats.values())).T
    q=np.quantile(ious,[0,.01,.5,.99,1])
    valid=bool(ious.mean()>.97 and q[1]>.90 and not tail.sum())
    tmp=DEPTH.with_suffix('.pending')
    with tmp.open('xb') as f:np.save(f,out)
    assert not DEPTH.exists()
    tmp.replace(DEPTH)
    pin(OUT/'summary.json',dict(n=len(stats),mean=float(ious.mean()),quantiles=q.tolist(),clipped=int(tail.sum()),
        n_lt_90=int((ious<.9).sum()),passed=valid,weights=None,protocol=digest(OUT/'protocol.json'),
        depth=digest(DEPTH),elapsed=time.time()-start,unit='offset box 8 analytic views and all 16 transforms passed'))
    publish(OUT/'progress.json',dict(phase='done',n=len(stats),pid=os.getpid()))


if __name__=='__main__':
    assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
    os.umask(0o077)
    STORE.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'prepare.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'summary.json').exists():run()

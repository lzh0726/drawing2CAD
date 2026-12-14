"""Estimate flat-face gray levels on training boxes only. Test a fixed map on synthetic renders."""
import os
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import cv2
import torch
from bench_manifest import RUN,read,digest,publish
from iter2_joint import pin
from iter27_planes import SCREEN,D
from no_retrieval_data64 import CACHE,ROOT,STEP,occupancy
from no_retrieval_axis_views import synthetic,encode,CONTROL
from no_retrieval_fit64 import load,field,W
from no_retrieval_cavity_controls import specimen
from no_retrieval_mass import overlap,cp
import no_retrieval_mass as mass


OUT=RUN/'no_retrieval/palette_controls_v1'


def palette(images,grids,train):
    counts=[[Counter() for j in range(3)] for k in D]
    boxes=[]
    for i in train:
        points=np.argwhere(grids[i]>127)
        if not len(points):continue
        span=np.ptp(points,axis=0)+1
        if min(span)<6 or len(points)/np.prod(span)<.97:continue
        for axis in range(3):
            center=(span/2)*np.eye(3)[axis]*STEP
            xy=np.floor((SCREEN@center)*np.sign(D[:,axis:axis+1])/4+32).astype(int)
            for j,(x,y) in enumerate(xy):
                if 1<=x<63 and 1<=y<63:
                    counts[j][axis].update((255-images[i,1,j,y-1:y+2,x-1:x+2].astype(int)).ravel().tolist())
        boxes.append(i)
        if len(boxes)==30:break
    assert len(boxes)==30
    items=[[c.most_common(1)[0] for c in line] for line in counts]
    table=np.asarray(items)
    assert table[:,:,1].min()>=135
    return dict(source='first 30 near-cuboids among 9223 auxiliary training shapes',
                frame='8 cameras x world-normal (x,y,z)',gray=table[:,:,0].tolist(),pixels=table[:,:,1].tolist(),indices=boxes)


def rendered_gray():
    # Same two-sided light and bronze albedo as the local OCCT renderer.
    f=D/np.sqrt(3.)
    l=.25*SCREEN[:,0]-.35*SCREEN[:,1]+.90*f
    l/=np.linalg.norm(l,axis=1,keepdims=True)
    h=l+f
    h/=np.linalg.norm(h,axis=1,keepdims=True)
    rgb=np.array([172,134,84])*(.30+.7*abs(l)[:,:,None])+255*.16*abs(h)[:,:,None]**14
    return cv2.cvtColor(rgb.astype('uint8'),cv2.COLOR_RGB2GRAY)


def adapt(raw,source,dst):
    ret=[]
    for j,m in enumerate(raw):
        v=cv2.cvtColor(m,cv2.COLOR_BGR2GRAY)
        out=v.copy()
        for a,c in enumerate(source[j]):
            out[v==c]=dst[j,a]
        ret.append(cv2.cvtColor(out,cv2.COLOR_GRAY2BGR))
    return ret


def run():
    torch.set_num_threads(6)
    data=read(ROOT/'dataset.json')
    assert digest(ROOT/'indices.json')==data['indices']
    dem=read(ROOT/'indices.json')
    assert len(dem['train'])==9223 and max(dem['train'])<min(dem['check'])
    def arrays(k):
        p=CACHE/(k+'.npy')
        assert digest(p)==data['hashes'][k]
        return np.load(p,mmap_mode='r',allow_pickle=False)
    table=palette(arrays('images'),arrays('fields'),dem['train'])
    target=np.asarray(table['gray'])
    src=rendered_gray()
    assert all(len(set(v))==3 for v in src)
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),table=table,local=src.tolist(),
        training=digest(ROOT/'dataset.json'),camera=digest(CONTROL/'design.json'),weights=digest(W),
        method='Exact gray on local rendered axes mapped to modal training shades; never read a target CAD in prediction.',
        primary='Joint gray and edge adaptation on synthetic shapes only; compare unchanged, gray alone, and uniform gray control.'))
    rows=synthetic()
    features=[]
    for q in rows:
        raw=[cv2.imread(p) for p in q['images']]
        a=encode(raw)
        b=encode(adapt(raw,src,target))
        c=encode(adapt(raw,src,np.full_like(target,82)))
        assert np.array_equal(a[0],b[0]) and np.array_equal(a[0],c[0])
        h=a.copy()
        h[1]=b[1]
        features.extend([a,h,b,c])
    model=load('cpu')
    pred=field(model,torch.from_numpy(np.stack(features)),'cpu').numpy()
    assert pred.shape==(144,64,64,64)
    import hashlib
    pin(OUT/'sealed.json',dict(n=36,protocol=digest(OUT/'protocol.json'),predictions=hashlib.sha256(pred.tobytes()).hexdigest()))
    design=read(CONTROL/'design.json')['cases']
    mass.OUT=OUT
    worker=mass.sandbox()
    def score(j):
        t=design[j]
        code,vol=specimen(t['group'],t['larger_void'],t['axis'])
        r=worker.sandbox_run(dict(exec_render=True,code=code,render_views=False,audit_projection=True,lattice=True,
                                  cand_timeout=90),timeout=145)['report']
        assert r['valid_single'] and abs(r['volume']/vol-1)<1e-6
        span=cp.image_boxes(rows[j]['images'])[:,2:].max()
        px=span/np.asarray(r['boxes'])[:,2:].max()
        tri=np.frombuffer(base64.b64decode(r['tri']),'<f4').reshape(-1,3,3).astype(float)
        grid,odd=occupancy((tri-np.asarray(r['center']))*px,6)
        assert odd<400 and abs(grid.sum()/(vol*(px/STEP)**3)-1)<.035
        return dict(axis=t['axis'],group=t['group'],soft=[overlap(g,grid) for g in pred[4*j:4*j+4]],
            mass=[float(g.sum()) for g in pred[4*j:4*j+4]])
    with ThreadPoolExecutor(6) as ex:meas=list(ex.map(score,range(len(rows))))
    s=np.array([q['soft'] for q in meas])
    m=np.array([q['mass'] for q in meas])
    obs=[j for j in range(0,len(meas),2) if meas[j]['group'] not in ('closed','occluded')]
    sign=(m[obs]-m[np.array(obs)+1])>1.e-3*m[obs]
    delta=s[:,2]-s[:,0]
    pin(OUT/'summary.json',dict(arms=['unchanged','gray_only','gray_and_edges','uniform'],n=36,mean=s.mean(0).tolist(),
        axis_means=[s[[q['axis']==k for q in meas]].mean(0).tolist() for k in range(3)],
        direction_correct=sign.sum(0).tolist(),direction_total=len(obs),wins=int((delta>1.e-6).sum()),losses=int((delta< -1.e-6).sum()),
        seal=digest(OUT/'sealed.json'),details=meas))


if __name__=='__main__':
    assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
    os.umask(0o077)
    run()

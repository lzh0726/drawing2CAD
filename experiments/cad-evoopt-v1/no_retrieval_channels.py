"""Synthetic-only X/Y→Z input interventions on matched pairs. Never applied to real cases."""
import base64,hashlib
import os
import cv2
import numpy as np
import torch
from pathlib import Path
from bench_manifest import RUN,read,digest
from iter2_joint import pin
from no_retrieval_axis_views import ROT,views,encode,SYNTH,load,field,W,OUT as SOURCE
from no_retrieval_cavity_controls import GROUPS,specimen
from no_retrieval_data64 import occupancy,STEP
from no_retrieval_mass import overlap
from no_retrieval_fork import cp
import no_retrieval_mass as mass

OUT=RUN/'no_retrieval/synthetic_channels_v1'


def images(k,axis,flag):
    code,_=specimen(k,flag,axis)
    p=SYNTH/hashlib.sha256(code.encode()).hexdigest()[:24]
    files=sorted(p.glob('*.png'))
    assert len(files)==8
    return [cv2.imread(str(f)) for f in files],list(map(str,files))


def main():
    torch.set_num_threads(6)
    assert digest(SOURCE/'sealed.json')==read(SOURCE/'summary.json')['seal']
    pin(OUT/'design.json',dict(script=digest(Path(__file__)),weights=digest(W),source=digest(SOURCE/'summary.json'),
         test='24 rotations. For each of 8 binary masks replace selected channels of a screen rotation with those of true Z rendering. Diagnostic upper controls only.'))
    rows=[]
    quality=[]
    tests=[]
    for k in GROUPS:
        for side in (False,True):
            z,_=images(k,2,side)
            ref=encode(z)
            for a in [0,1]:
                r,_=images(k,a,side)
                warped,_=views(r,ROT[a+1])
                inp=encode(warped)
                def masks(seq):
                    return np.stack([cv2.inRange(t,(0,0,0),(232,232,232))>0 for t in seq])
                m,n=masks(warped),masks(z)
                x,y=np.stack(warped),np.stack(z)
                quality.append([float((m&n).sum()/(m|n).sum()),float(np.abs(x.astype(float)-y)[m&n].mean()),
                     float((x.max(-1)<32).sum()/(y.max(-1)<32).sum())])
                tests.append((k,side,a))
                for bits in range(8):
                    rows.append(np.stack([ref[j] if bits&(1<<j) else inp[j] for j in range(3)]))
    net=load('cpu')
    output=field(net,torch.from_numpy(np.stack(rows)),'cpu').numpy()
    assert output.shape==(192,64,64,64)
    pin(OUT/'sealed.json',dict(pred=hashlib.sha256(output.tobytes()).hexdigest(),design=digest(OUT/'design.json')))
    mass.OUT=OUT
    bridge=mass.sandbox()
    measurements=[]
    previous={}
    for j,(k,side,a) in enumerate(tests):
        if (k,side) not in previous:
            _,paths=images(k,2,side)
            code,vol=specimen(k,side,2)
            r=bridge.sandbox_run(dict(exec_render=True,code=code,cand_timeout=90,lattice=True,audit_projection=True,
                                  render_views=False),timeout=150)['report']
            assert r['valid_single'] and abs(r['volume']/vol-1)<1.e-6
            pixels=cp.image_boxes(paths)[:,2:].max()/np.asarray(r['boxes'])[:,2:].max()
            v=np.frombuffer(base64.b64decode(r['tri']),'<f4').reshape(-1,3,3).astype(float)
            truth,odd=occupancy((v-np.asarray(r['center']))*pixels,6)
            assert odd<400 and abs(truth.sum()/(vol*(pixels/STEP)**3)-1)<.035
            previous[k,side]=truth
        measurements.append([overlap(previous[k,side],t) for t in output[8*j:8*j+8]])
    result={'+'.join(c for j,c in enumerate(['mask','gray','edge']) if k&(1<<j)) or 'warped':float(v)
            for k,v in enumerate(np.mean(measurements,0))}
    pin(OUT/'summary.json',dict(n=24,channel_restored=result,mask_iou_rgb_diff_dark_ratio=np.mean(quality,0).tolist(),
         controls=tests,metric='64-cubed synthetic soft overlap on known rotation, not OCCT or inference method',values=measurements,
         seal=digest(OUT/'sealed.json')))


if __name__=='__main__':
    os.umask(0o077)
    assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
    main()

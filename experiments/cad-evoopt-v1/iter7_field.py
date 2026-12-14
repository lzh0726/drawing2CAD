"""Fit dimensions from six image residuals. The opposite pair 0,7 is reserved for acceptance."""
import base64
import cv2
import numpy as np
from iter2_rank import cp
from iter2_joint import sha
from iter6_rgb import registered
from size_slots import dimensions, prescribe

cv2.setNumThreads(1)
FIT=slice(1,7)
CHECK=[0,7]
STEP=.055
BUDGET=22


def fields(images):
    result=[]
    for pic in images:
        g=cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY)
        mask=(g<232).astype(np.uint8)
        outline=mask-cv2.erode(mask,np.ones((3,3),np.uint8))
        ink=(g<32)|outline.astype(bool)
        def dist(m):return cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5)
        edge=dist(~ink)
        signed=dist(mask)-dist(1-mask)
        channels=[np.tanh(signed/9)*.4,np.exp(-edge/4),np.exp(-edge/14)*.65]
        result.append(cv2.resize(np.stack(channels,2),(64,64),interpolation=cv2.INTER_AREA))
    return np.array(result,dtype=np.float32),np.max(images,3)<232


def residuals(feat,ref):
    x,m=feat
    y,n=ref
    e=x-y
    error=np.square(e).mean((1,2,3))
    sil=(m&n).sum((1,2))/(m|n).sum((1,2)).clip(1)
    return e[FIT].ravel(),dict(fit=float(error[FIT].mean()),check=float(error[CHECK].mean()),
           sil=float(sil[FIT].mean()),hold_sil=float(sil[CHECK].mean()))


def step(r,j):
    # One unit is one log-step. Damping prevents weak or identical columns from exploding.
    norm=np.linalg.norm(j,axis=0)
    regularizer=np.maximum(.08*norm**2,.015*norm.max()**2+1.e-6)
    move=np.linalg.solve(j.T@j+np.diag(regularizer),-j.T@r)
    return np.clip(STEP*move,-.20,.20)


def accept(old,new):
    return (new['fit']<old['fit']*.97 and new['sil']>=old['sil']-.005 and
            new['check']<=old['check'] and new['hold_sil']>=old['hold_sil']-.005)


def fit(img,code,bridge):
    target=np.stack([cv2.imread(p,cv2.IMREAD_COLOR) for p in img['images']])
    assert target.shape==(8,256,256,3)
    ref=fields(target)
    origin=cp.image_boxes(img['images'])
    x=np.array([v for _,v,_ in dimensions(code)])
    zero=np.zeros(len(x))
    history=[]
    best=None
    def probe(z):
        nonlocal best
        program=prescribe(code,{i:float(x[i]*np.exp(u)) for i,u in enumerate(z) if abs(u)>1.e-7})
        row=dict(z=z.tolist(),sha=sha(program),ok=False)
        history.append(row)
        assert len(history)<=BUDGET
        try:
            ret=bridge.sandbox_run(dict(exec_render=True,code=program,render_views=True,audit_projection=True,
                cand_timeout=90),timeout=135)
        except bridge.OCCTCandidateError:return None
        if not ret.get('ok') or not ret['report']['valid_single']:return None
        pics=np.stack([cv2.imdecode(np.frombuffer(base64.b64decode(f),np.uint8),cv2.IMREAD_COLOR)
                       for f in ret['pngs_b64']])
        b=np.array(ret['report']['boxes'])
        pixels=registered(pics,b,origin)
        r,stats=residuals(fields(pixels),ref)
        assert np.isfinite(r).all()
        row.update(ok=True,**stats)
        if best is None or (row['fit']<best[0]['fit'] and row['sil']>=history[0]['sil']-.005):
            best=(row,program,r,z.copy())
        return r

    base=probe(zero)
    if base is not None and len(x):
        columns=[]
        for u in np.eye(len(x))*STEP:
            a,b=probe(-u),probe(u)
            if a is not None and b is not None:col=(b-a)*.5
            elif a is not None:col=base-a
            elif b is not None:col=b-base
            else:col=np.zeros_like(base)
            columns.append(col)
        j=np.stack(columns,1)
        for _ in range(3):
            if len(history)>=BUDGET:break
            row,_,r,center=best
            delta=step(r,j)
            if np.max(abs(delta))<.002:break
            for rate in (1.,2.,.5):
                proposal=np.clip(center+rate*delta,-.28,.28)
                if np.max(abs(proposal-center))<.001:continue
                probe(proposal)
                if best[0] is not row or len(history)>=BUDGET:break
            if best[0] is row:break
    change=bool(best is not None and accept(history[0],best[0]))
    return dict(ok=base is not None,initial=sha(code),trials=history,changed=change,
            code=best[1] if change else code,delta=best[3].tolist() if change else zero.tolist())

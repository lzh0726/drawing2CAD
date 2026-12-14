"""Test a fixed screen-space palette transfer before using a train-image ranker on generated programs."""
import os
from pathlib import Path
import cv2
import numpy as np

from bench_manifest import RUN, digest, read, publish
from iter2_joint import pin
from iter2_index import describe
from iter6_transfer_sample import OUT as INPUT, STORE

OUT=RUN/'iteration2/render_calibration'
GATE=dict(min_n=28,min_median=.95,min_p10=.90,min_drop=.20)
cv2.setNumThreads(1)


def gray(x):
    return np.stack([cv2.cvtColor(p,cv2.COLOR_BGR2GRAY) for p in x])


def align(synth,boxes,scale):
    assert np.asarray(synth).shape==(8,256,256,3)
    result=[]
    for m,b in zip(synth,boxes):
        mask=cv2.inRange(m,(0,0,0),(232,232,232))
        x,y,w,h=cv2.boundingRect(mask)
        assert min(w,h)>0
        sx,sy=scale*b[2:]/[w,h]
        dx,dy=127.5+scale*b[:2]-[sx*(x+(w-1)/2),sy*(y+(h-1)/2)]
        a=np.array([[sx,0,dx],[0,sy,dy]])
        result.append(cv2.warpAffine(m,a,(256,256),flags=cv2.INTER_NEAREST,borderValue=(255,255,255)))
    return np.stack(result)


def registered(synth,boxes,reference):
    return align(synth,boxes,reference[:,2:].max()/boxes[:,2:].max())


def load(row):
    f=STORE/(row['id']+'.npz')
    assert row['ok'] and digest(f)==row['sha']
    with np.load(f,allow_pickle=False) as m:
        assert row['origin']==m['target'].tolist() and row['boxes']==m['boxes'].tolist()
        assert describe(m['real'])[1]==row['source']
        return m['real'],m['synth'],m['boxes'],m['target'],m['dims']


def fit(rows):
    joint=np.zeros((256,256),np.int64)
    spans=[]
    for row in rows:
        if not row['ok']:continue
        x,y,b,a,dims=load(row)
        u,v=gray(x),gray(registered(y,b,a))
        # Exclude ink, background, and their one-pixel transition zones when matching paint.
        ok=((v>10)&(u>10)&(v<222)&(u<222)).astype('uint8')
        core=np.stack([cv2.erode(z,np.ones((3,3),np.uint8)) for z in ok]).astype(bool)
        joint+=np.bincount(v[core].astype('int32')*256+u[core],minlength=65536).reshape(256,256)
        spans.append(float(np.median(a[:,2:]/b[:,2:])*np.linalg.norm(dims)))
    count=joint.sum(1)
    med=np.argmax(joint.cumsum(1)>=(count[:,None]+1)//2,1)
    support=np.flatnonzero(count>=150)
    lut=np.arange(256)
    lut[25:204]=np.rint(np.interp(lut[25:204],support,med[support]))
    return dict(diagonal_median=float(np.median(spans)),lut=lut.tolist(),n=len(spans))


def color(x,model):
    y=np.asarray(model['lut'],dtype=np.uint8)[gray(x)]
    return np.repeat(y[...,None],3,axis=-1)


def compare(real,synth):
    a=describe(real)[0].astype('float64')
    b=describe(synth)[0].astype('float64')
    dot=(a*b).sum(1)
    parts=dot/((a*a+b*b).sum(1)-dot+1.e-6)
    x,y=gray(real),gray(synth)
    fg=(x<233)&(y<233)
    paint=fg&(x>10)&(y>10)
    assert paint.any()
    err=np.abs(x.astype('int16')-y)
    return dict(sim=float(parts@[.55,.30,.15]),mask=float(parts[0]),edge=float(parts[2]),
                paint_mae=float(err[paint].mean()),foreground_mae=float(err[fg].mean()))


def run():
    rows=read(INPUT/'sealed.json')
    assert len(rows)==64 and [r['id'] for r in rows]==read(INPUT/'protocol.json')['ids']
    pin(OUT/'protocol.json',dict(input=digest(INPUT/'sealed.json'),script=digest(Path(__file__)),gate=GATE,
        primary='palette after registration; confirm on last 32; same program vs training render',
        conditions=['original','registered','palette','diagonal']))
    calib=fit(rows[:32])
    assert calib['n']>=GATE['min_n']
    pin(OUT/'calibration.json',calib)
    results=[]
    for row in rows[32:]:
        if not row['ok']:continue
        x,y,b,a,dims=load(row)
        same=registered(y,b,a)
        geom=align(y,b,calib['diagonal_median']/np.linalg.norm(dims))
        results.append(dict(original=compare(x,y),registered=compare(x,same),
                            palette=compare(x,color(same,calib)),diagonal=compare(x,color(geom,calib))))
    assert len(results)>=GATE['min_n']
    pin(OUT/'measurements.json',results)
    summary={}
    for arm in results[0]:
        z=np.array([r[arm]['sim'] for r in results])
        stats={k:float(np.mean([r[arm][k] for r in results])) for k in results[0][arm]}
        stats.update(median=float(np.median(z)),p10=float(np.quantile(z,.1)))
        summary[arm]=stats
    c=summary['palette']
    drop=1-c['paint_mae']/summary['registered']['paint_mae']
    passed=c['median']>=GATE['min_median'] and c['p10']>=GATE['min_p10'] and drop>=GATE['min_drop']
    publish(OUT/'report.json',dict(n=len(results),fit=calib['n'],failed=64-calib['n']-len(results),methods=summary,
        paint_error_drop=drop,passed=passed,gate=GATE,protocol=digest(OUT/'protocol.json'),
        calibration=digest(OUT/'calibration.json'),measurements=digest(OUT/'measurements.json')))


if __name__=='__main__':
    os.umask(0o077)
    if not (OUT/'report.json').exists():run()

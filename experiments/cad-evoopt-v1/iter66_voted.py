"""Replay frozen train-only three-vote cuts on retrieved solids rendered in a new pose."""
import ast
from pathlib import Path
import numpy as np
import torch
from iter54_repeat import s,first,more,apply,propose,read,digest,OUT as OLD
from iter55_cut import frame,measured,retry
from iter11_pose import rotation,transform
from iter2_library import training_code


def orient(a,k):
    r=rotation(k)
    perm=np.abs(r).argmax(1)
    flip=tuple(np.flatnonzero(r.sum(1)<0))
    return np.ascontiguousarray(np.flip(a.transpose(perm),flip))


def registered(row,blob,mask):
    measurement=measured(blob,mask)
    v=retry(blob,mask)[1] if measurement is None else measurement[0]
    if v is None:return
    c,d,vol,step=frame(blob,mask,v)
    k=row['turn']
    src=training_code(dict(id=row['source']))
    ref=transform(src,k) if k else src
    assert row['code'].startswith(ref)
    suffix=row['code'][len(ref):]
    offset=np.zeros(3)
    if suffix:
        marker='\nresult = result.translate('
        assert suffix.startswith(marker) and suffix.endswith(')')
        offset=np.array(ast.literal_eval(suffix[len(marker):-1]),float)
    assert offset.shape==(3,) and np.isfinite(offset).all()
    r=rotation(k)
    return orient(v,k),(r@c+offset,abs(r)@d,vol,step)


def predictors():
    nets=[]
    for root,h in [(s.LEARN,'f8dcc27546e9d4735c80868bc96424202e91f196be5de133461f6826571ad18e'),
                   (s.MODEL,'de9dd222c6900ab12bae84bbb0983f98a619e52aafd63f559ab4981633a67d88')]:
        assert digest(root/'network.pt')==h
        m=s.train.Network()
        m.load_state_dict(torch.load(root/'network.pt',map_location='cpu',weights_only=True))
        nets.append(m.eval())
    assert digest(s.CAL/'table.json')=='238d95a7f1db88e834bfd257a029940c48438ecaef54468e7eed0b1d19be6dcc'
    return (*nets,np.array(read(s.CAL/'table.json')['values']))


@torch.inference_mode()
def predict(models,photos):
    m,n,table=models
    x=s.train.lift(torch.from_numpy(photos))
    p=s.correct(m(x).sigmoid().numpy()*255,table).astype(float)/255
    q=n(x).sigmoid().numpy().astype(float)
    assert np.isfinite(p).all() and np.isfinite(q).all()
    return p,q


def select(grid,p,q):
    a=grid.astype(float)/255
    if not s.connected(a>0):return []
    boxes=propose(a,p,q)
    b=first(a,boxes)
    if np.array_equal(a,b):return []
    return [boxes,*more((b,a.sum(),p,q))]


def check(models):
    # Check all 24 pose transforms at thousands of unequal, off-center points.
    a=np.arange(32**3).reshape(32,32,32)
    xyz=np.indices(a.shape).reshape(3,-1)
    for k in range(24):
        dest=(rotation(k)@(xyz-15.5)+15.5).astype(int)
        assert np.array_equal(orient(a,k)[tuple(dest)],a.ravel())
    assert digest(OLD/'report.json')=='83b0c4b1dfbb6504decd93f45d7a016ca9406900e3bf5dcafe182a12d88f7ef8'
    assert digest(OLD/'blind.json')==read(OLD/'report.json')['blind']
    assert digest(s.NEW)==read(s.D/'report.json')['grid']['grid']
    grid=np.load(s.NEW,mmap_mode='r',allow_pickle=False)
    features=s.features()
    rows=read(OLD/'blind.json')['rows']
    group=lambda r:len(r['same'])+int(r.get('extra',False))
    tests=[r for k in range(4) for r in [v for v in rows if group(v)==k][:12]]
    assert len(tests)==48
    for i in range(0,len(tests),12):
        block=tests[i:i+12]
        p,q=predict(models,features[[r['q'] for r in block]])
        for row,h,g in zip(block,p,q):
            x=grid[row['candidate']]
            a=x.astype(float)/255
            old=apply(first(a,row['first']),row['same'])
            ops=select(x,h,g)
            assert len(ops)==group(row) and np.array_equal(apply(a,ops),old)

"""Pair Dev-Evolve Norm IoU reports by ID. Usage: dev_size_pair.py JOINT.json COORDINATE.json"""
import argparse
import json
from pathlib import Path

import numpy as np


def load(path):
    rows=json.loads(path.read_bytes())['cases']
    cases={r['id']:r for r in rows}
    if len(cases)!=39 or len(rows)!=39 or not all(isinstance(k,str) and k for k in cases):
        raise ValueError('Expected 39 unique case IDs')
    for r in rows:
        a,b,n=r['before'],r['after'],r['probes']
        if not (type(n) is int and 0<=n<=32 and 0<=a<=1 and 0<=b<=1 and abs(b-a-r['delta'])<=1e-12):
            raise ValueError('Invalid budget, IoU or delta for '+r['id'])
    return cases


def stats(x):
    samples=np.random.default_rng(42).choice(x,(10000,len(x))).mean(1)
    return dict(n=len(x),mean=float(x.mean()),ci95=np.quantile(samples,[.025,.975]).tolist())


def compare(ids,d):
    i=int(d.argmax())
    omitted=dict(id=ids[i],delta=float(d[i]),**stats(np.delete(d,i))) if d[i]>0 else None
    return dict(**stats(d),gain=int((d>1e-6).sum()),tie=int((abs(d)<=1e-6).sum()),
                loss=int((d< -1e-6).sum()),without_largest_gain=omitted)


def pair(joint,coordinate):
    if joint.keys()!=coordinate.keys() or any(r['before']!=coordinate[k]['before'] for k,r in joint.items()):
        raise ValueError('Case IDs or starting Norm IoU differ')
    ids=sorted(joint)
    before,j,c=[np.array([rows[k][key] for k in ids],float) for rows,key in
                ((joint,'before'),(joint,'after'),(coordinate,'after'))]
    levels={name:dict(**stats(x),ge_060=int((x>=.60).sum()))
            for name,x in (('before',before),('joint',j),('coordinate',c))}
    return dict(n=39,metric='Norm IoU',bootstrap_draws=10000,seed=42,tie_tolerance=1e-6,
                levels=levels,joint_minus_coordinate=compare(ids,j-c),
                joint_minus_before=compare(ids,j-before),coordinate_minus_before=compare(ids,c-before))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('joint',type=Path)
    parser.add_argument('coordinate',type=Path)
    args=parser.parse_args()
    print(json.dumps(pair(load(args.joint),load(args.coordinate)),allow_nan=False,indent=2))

from bench_manifest import RUN, SIM, MAN, read, lines, digest, publish
from pathlib import Path
"""Dev-Mine only. Retrospective replay on archived gen_014 revisions, without inference."""
import ast
import json
import hashlib
import os
import numpy as np
from judge_v2 import matrix
from bench_manifest import write
from stage0_calibrate import CEIL

OUT = RUN/'diagnostics/dev_mine_risk'


def characterize(code):
    tree = ast.parse(code)
    nums=[]
    cuts=0
    for n in ast.walk(tree):
        if isinstance(n,ast.Constant) and type(n.value) in (float,int):
            nums.append(n.value)
            n.value=0
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='cut':
            cuts+=1
    return ast.dump(tree),nums,cuts


def replay(row, code, valid, weights):
    sid=row['id']
    base,edit=(row['stages'][k] for k in ('b1','final'))
    valid_pair=all(valid[(sid,k)] for k in (base,edit))
    risks=[]
    decision=None
    if base!=edit and valid_pair:
        a,x,m=characterize(code[sid,base])
        b,y,n=characterize(code[sid,edit])
        if a==b and sum(i!=j for i,j in zip(x,y))>len(x)/2: risks.append('numeric_majority')
        if n>m: risks.append('extra_cut')
        views=[]
        for k in (base,edit):
            cache=read(RUN/'stage0/features'/sid/(k+'.json'))
            assert cache['id']==sid and cache['key']==k
            views.append(matrix(cache['views']))
        delta=views[1]-views[0]
        decision=bool(delta.mean(0)@weights>.003 and delta[:,0].mean()>=-.02 and (delta@weights).min()>-.05)
    return dict(id=sid,base=base,edit=edit,valid_pair=valid_pair,risks=risks,visual_accept=decision)


def stats(diff):
    x=np.asarray(diff)
    assert x.shape==(200,) and np.isfinite(x).all()
    ci=np.quantile(np.random.default_rng(42).choice(x,(10000,len(x))).mean(1),[.025,.975])
    return dict(gain=int((x>1e-6).sum()),loss=int((x< -1e-6).sum()),delta=float(x.mean()),ci95=ci.tolist())


def main():
    os.umask(0o077)
    split=read(SIM/'split_audit.json')
    assert split['status']=='passed' and not any(split['intersections'].values())
    assert digest(SIM/'phase1_cases.jsonl')==split['phase1_cases_sha256']
    ids={x['id'] for x in lines(SIM/'phase1_cases.jsonl') if x['split']=='dev_mine'}
    assert len(ids)==200 and not ids.intersection(x['id'] for x in lines(MAN/'bench.jsonl'))
    rows=sorted((x for x in lines(CEIL/'candidate_meta.jsonl') if x['id'] in ids),key=lambda x:x['id'])
    assert len(rows)==200 and {r['id'] for r in rows}==ids
    code={(x['id'],x['key']):x['code'] for x in lines(CEIL/'blind_candidates.jsonl') if x['id'] in ids}
    valid={(x['id'],x['key']):x['valid_single'] for x in lines(CEIL/'blind_scores.jsonl') if x['id'] in ids}
    assert all(hashlib.sha256(c.strip().encode()).hexdigest()==k for (sid,k),c in code.items() if valid[sid,k])
    lock=RUN/'stage0_v2_lock.json'
    items=[replay(r,code,valid,read(lock)['weights']) for r in rows]
    seal=OUT/'selection.json'
    write(seal,json.dumps(dict(script=digest(Path(__file__)),lock=digest(lock),choices=items),sort_keys=True).encode(),immutable=True)
    scores={(x['id'],x['key']):x['metrics'] for x in lines(CEIL/'reference_scores.jsonl') if x['id'] in ids}
    out={}
    for field in ('iou_paper_normalized','iou_scale_aligned','iou_raw'):
        before=[];final=[];policy=[];joint=[];rescue=[]
        for rec in items:
            x,y=(scores[rec['id'],rec[k]] for k in ('base','edit'))
            a,b=x[field],y[field]
            assert rec['valid_pair']==bool(x['valid_single'] and y['valid_single'])
            before.append(a); final.append(b)
            policy.append(a if rec['risks'] else b)
            kept=a if rec['visual_accept'] is False else b
            joint.append(kept)
            rescue.append(a if rec['risks'] else kept)
        names=('b1','historical_final','guard','visual','visual_guard')
        arrays=dict(zip(names,map(np.asarray,(before,final,policy,joint,rescue))))
        out[field]=dict(means={k:float(x.mean()) for k,x in arrays.items()},
                        guard_vs_final=stats(arrays['guard']-arrays['historical_final']),
                        visual_guard_vs_visual=stats(arrays['visual_guard']-arrays['visual']))
    publish(OUT/'result.json',dict(dataset='dev_mine gen_014',n=len(rows),seal_sha256=digest(seal),
        changed_single=sum(x['visual_accept'] is not None for x in items),
        marked=sum(bool(x['risks']) for x in items),marked_visual=sum(bool(x['risks']) and x['visual_accept'] is True for x in items),
        metrics=out))
    r=read(OUT/'result.json')
    print(r['changed_single'],r['marked'],r['marked_visual'],out['iou_paper_normalized'])


if __name__=='__main__':
    main()


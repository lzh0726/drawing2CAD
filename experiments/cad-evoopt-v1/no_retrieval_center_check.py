"""Recheck the observed image frame on the eight new constructed parts. Diagnostic only."""
from concurrent.futures import ThreadPoolExecutor
import base64
from pathlib import Path
import os
import numpy as np
from bench_manifest import RUN,lines,digest,read
from iter2_joint import pin,sha,NORM,RAW,SCALE
from iter2_rank import registered
from iter2_wire import wire_score
from no_retrieval_fork import cp
from no_retrieval_external_smoke import REF,OUT as JOB

OUT=RUN/'no_retrieval/image_center_check_v1'


def frame_score(paths,worker,code):
    o=worker.sandbox_run(dict(exec_render=True,render_views=True,code=code,
        audit_projection=True,cand_timeout=90),timeout=150)
    assert o['report']['valid_single']
    renders=[base64.b64decode(x) for x in o['pngs_b64']]
    boxes=np.asarray(o['report']['boxes'],float)
    def evaluate(b):
        r=registered(paths,renders,b)
        w=wire_score(paths,renders,b)
        return dict(reg=r['reg'],wire=w,score=.4*r['reg']+.6*w,center_error=r['center'])
    center=boxes.copy()
    center[:,:2]=0.
    return dict(original=evaluate(boxes),centered=evaluate(center))


def main():
    os.umask(0o077)
    OUT.mkdir(parents=True,exist_ok=True)
    report=read(JOB/'report.json')
    assert report['valid_single']==report['n']==8 and report['seals']['C']==digest(JOB/'C/sealed.json')
    pin(OUT/'protocol.json',dict(source=digest(JOB/'report.json'),replay='diagnostic after failure inspection; synthetic 8 only',
        runner=digest(Path(__file__)),rule='If all eight observed masks centered within 1px, compare C and union with zero projected center offset. Retain common scale. Revert only for >.015 gain and silhouette drop <.005.'))
    old={q['id']:q['code'] for q in read(JOB/'C/sealed.json')['rows']}
    cp.OUT=OUT
    worker=cp.sandbox()
    def one(r):
        i=r['id']
        p=JOB/'outputs'/i
        assert report['choices'][i]==digest(p/'result.json')
        m=read(p/'result.json')
        assert m['original']==sha(old[i]) and m['code']==digest(p/'result.py')
        changed=m['original']!=m['code']
        centered=bool(abs(cp.image_boxes(r['images'])[:,:2]).max()<=1.)
        prev=frame_score(r['images'],worker,old[i])
        curr=frame_score(r['images'],worker,(p/'result.py').read_text()) if changed else prev
        a,b=prev['centered'],curr['centered']
        keep=centered and a['reg']>=b['reg']-.005 and a['score']>b['score']+.015
        return i,dict(C=prev,union=curr,centered=centered,decision='C' if keep else 'union')
    with ThreadPoolExecutor(4) as pool:
        preds=dict(pool.map(one,lines(JOB/'images.jsonl')))
    pin(OUT/'sealed.json',preds)
    truth=read(REF/'summary.json')
    assert truth['report']==digest(JOB/'report.json') and truth['protocol']==digest(REF/'protocol.json')
    keyed={(v['group'],v['side']):v for v in truth['cases']}
    cases=[]
    for desc in read(REF/'protocol.json')['cases']:
        group=desc['group'],desc['side']
        sel=preds[desc['id']]
        q=keyed[group]
        cases.append(dict(group=group,**sel,before=q['union'],after=q[sel['decision']]))
    summary={k:{f:float(np.mean([v[k][f] for v in cases])) for f in (NORM,SCALE,RAW,'valid_single')} for k in ('before','after')}
    pin(OUT/'summary.json',dict(n=8,arms=summary,reverted=sum(v['decision']=='C' for v in cases),cases=cases,
        diagnostic_only=True,source=digest(REF/'summary.json'),seal=digest(OUT/'sealed.json')))


if __name__=='__main__':main()

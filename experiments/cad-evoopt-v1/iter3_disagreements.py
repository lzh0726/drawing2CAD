from pathlib import Path
import base64
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import os
from bench_manifest import RUN, MAN, lines, digest, read
from iter2_joint import NORM, pin
from iter2_bank import OUT as BANK
from score_stage import p1

D=BANK/'dev'
OUT=RUN/'iteration2/disagreements'


def measure(s):
    axes=np.array(s['dimensions'],dtype=float)
    assert s['valid'] and min(axes)>0
    return dict(fill=float(s['volume']/axes.prod()),faces=int(s['faces']),dims=axes.tolist(),
                thin=float(min(axes)/max(axes)))


def describe_case(row):
    sid=row['id']
    m=row['metrics']
    selected=row['arm']
    best=max(m,key=lambda k:m[k][NORM])
    ref=next(r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev' and r['id']==sid)
    p=Path(ref['step_path'])
    assert digest(p)==ref['step_sha256']
    b=read(D/'blind'/(sid+'.json'))
    truth=measure(p1.bridge.sandbox_run(dict(step_b64=base64.b64encode(p.read_bytes()).decode()),timeout=120))
    def info(key):
        x=p1.bridge.sandbox_run(dict(exec_render=True,code=b['codes'][key],render_views=False,cand_timeout=90),timeout=130)
        assert x['ok'] and x['report']['valid_single']
        a=measure(x['report'])
        a.update(arm=key,iou=m[key][NORM],sil=b['visual'][key]['reg'],wire=b['visual'][key]['wire'])
        return a
    return dict(id=sid,truth=truth,selected=info(selected),best=info(best))


if __name__=='__main__':
    os.umask(0o077)
    assert digest(D/'sealed.json')==read(D/'report.json')['seal']
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    subjects=[r for r in read(D/'paired.json') if max(v[NORM] for v in r['metrics'].values())-r['metrics'][r['arm']][NORM]>.10]
    pin(OUT/'protocol.json',dict(assessments=digest(D/'paired.json'),measure='volume fraction, sheet thickness ratio and topological faces on dev regrets >0.1; diagnostic only'))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(describe_case,subjects))
    pin(OUT/'report.json',dict(n=len(results),cases=sorted(results,key=lambda p:p['selected']['iou']-p['best']['iou'])))

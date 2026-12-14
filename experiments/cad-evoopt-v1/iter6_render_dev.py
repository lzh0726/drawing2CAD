"""Prepare symmetric developer reranking from executable programs under one renderer."""
from concurrent.futures import ThreadPoolExecutor
import base64
import fcntl
import os
from pathlib import Path
import time

import cv2
import numpy as np
from bench_manifest import RUN, MAN, lines, read, publish, digest
from iter2_joint import pin, sha
from iter2_bank import OUT as BANK, cp
from iter2_wire import wire_score
from iter2_rank import registered
from iter2_index import describe, query
from iter6_rgb import OUT as COLOR, registered as align, color
from iter6_neighbors import OUT as TRANSFER

DEV=BANK/'dev'
OUT=RUN/'iteration2/render_dev'
STORE=Path('/data/lzh/cache/cad_evoopt_v1/render_dev')
cv2.setNumThreads(1)


def state(phase,**more):
    publish(OUT/'state.json',dict(pid=os.getpid(),phase=phase,at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**more))


def prep():
    state('prepare')
    assert read(COLOR/'report.json')['passed'] and read(TRANSFER/'report.json')['passed']
    assert read(COLOR/'report.json')['calibration']==digest(COLOR/'calibration.json')
    cal=read(COLOR/'calibration.json')
    assert digest(DEV/'sealed.json')==read(DEV/'report.json')['seal']
    imgs=lines(MAN/'image_dev.jsonl')
    expected={r['id']:r['sha'] for r in read(DEV/'sealed.json')}
    assert len(imgs)==len(expected)==60 and expected.keys()=={i['id'] for i in imgs}
    assert all(r in lines(MAN/'bench.jsonl') for r in imgs)
    assert digest(MAN/'bench.jsonl')==read(RUN/'manifest_audit.json')['blind_manifest']
    bridge=cp.sandbox()
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),palette=digest(COLOR/'calibration.json'),
        renderer=digest(Path(cp.OUT/'sandbox/cad_worker_a6000.py')),transfer=digest(TRANSFER/'report.json'),
        queries=digest(MAN/'image_dev.jsonl'),source=digest(DEV/'sealed.json'),rgb=digest(Path('iter6_rgb.py')),
        primary='same renderer and view registration for all executable programs; never use target STEP at selection',
        rule='if interval train gate passes, replace current at predicted gain >=0.02 and registered sil drop <=0.05',
        gates='paired delta >= .010, bootstrap lower >0, no lower validity and no timeout',
        mismatch='keep entire query unchanged if any execution fails or reg/wire deviation exceeds 0.01'))
    work={}
    groups={}
    for img in imgs:
        sid=img['id']
        path=DEV/'blind'/(sid+'.json')
        assert digest(path)==expected[sid]
        d=read(path)
        keys={}
        for k,v in d['visual'].items():
            if not v['ok']:continue
            code=d['codes'][k]
            token=sha(code)
            assert token==v['sha']
            work[token]=(img,code,v)
            keys[k]=token
        groups[sid]=dict(winner=d['three'],keys=keys)
    assert len(work)==297 and sum(len(g['keys']) for g in groups.values())==299
    assert all(work[token][0]['id']==sid for sid,row in groups.items() for token in row['keys'].values())
    state('render',n=len(work))
    def one(key):
        img,code,before=work[key]
        rec=OUT/'audit'/(key+'.json')
        f=STORE/(key+'.npy')
        if not rec.exists():
            out=dict(id=img['id'],code=key,ok=False)
            try:
                result=bridge.sandbox_run(dict(exec_render=True,code=code,render_views=True,audit_projection=True,cand_timeout=90),timeout=135)
            except bridge.OCCTCandidateError:
                result={}
            if result.get('ok') and result['report']['valid_single']:
                pictures=[base64.b64decode(t,validate=True) for t in result['pngs_b64']]
                boxes=np.asarray(result['report']['boxes'])
                reg=registered(img['images'],pictures,boxes)['reg']
                wire=wire_score(img['images'],pictures,boxes)
                delta=max(abs(reg-before['reg']),abs(wire-before['wire']))
                synth=np.stack([cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR) for b in pictures])
                current=align(synth,boxes,cp.image_boxes(img['images']))
                features=describe(current)[0]
                features[1]=describe(color(current,cal))[0][1]
                with f.with_suffix('.tmp').open('wb') as t:np.save(t,features,allow_pickle=False)
                f.with_suffix('.tmp').replace(f)
                out.update(ok=bool(delta<=.01),replay_delta=float(delta),reg=reg,wire=wire,file=digest(f))
            pin(rec,out)
        r=read(rec)
        assert r['code']==key and r['id']==img['id']
        if r['ok']:assert digest(f)==r['file']
        return r
    with ThreadPoolExecutor(max_workers=4) as pool:
        values=dict(zip(work,pool.map(one,work)))
    for g in groups.values():
        g['consistent']=all(values[h]['ok'] for h in g['keys'].values())
    pin(OUT/'sealed.json',dict(groups=groups,values=values,protocol=digest(OUT/'protocol.json')))
    total=sum(g['consistent'] for g in groups.values())
    publish(OUT/'report.json',dict(n=60,rows=299,programs=len(work),reproduced=sum(v['ok'] for v in values.values()),
            consistent=total,unmodified_due_to_replay=60-total,seal=digest(OUT/'sealed.json')))
    state('completed',consistent=total)


if __name__=='__main__':
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(parents=True,exist_ok=True)
    STORE.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:prep()
            except Exception:
                state('attention_required')
                raise

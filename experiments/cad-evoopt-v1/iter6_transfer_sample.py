"""Measure forward-render mismatch on training parts, disjoint from supervised-ranker holdout."""
import fcntl
import os
import time
import base64
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import cv2

from bench_manifest import RUN, SIM, digest, read, lines, publish
from iter2_index import CACHE, PARENT, query
from iter2_library import training_code
from iter2_joint import pin, sha
from iter2_rank import cp
from iter5_voxel import population, POOL

OUT=RUN/'iteration2/render_transfer'
STORE=Path('/data/lzh/cache/cad_evoopt_v1/render_transfer')
cv2.setNumThreads(1)


def state(phase,**kw):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**kw))


def fetch():
    items,train,held=population()
    eligible=[]
    for j in train:
        row=items[j]
        receipt=CACHE/'neighbors'/row['id']/'checked.json'
        if not receipt.is_file():continue
        m=read(receipt)
        if m['status']=='valid' and m['step']==row['step_sha256']:eligible.append(row)
        if len(eligible)==64:break
    assert len(eligible)==64
    assert not {r['id'] for r in eligible}.intersection(items[j]['id'] for j in held)
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),pool=digest(POOL),source=digest(PARENT),
        ids=[v['id'] for v in eligible],split='first 32 calibration, remaining 32 confirmation',
        objective='infer absolute image scale from candidate geometry only and check color transfer',
        worker=digest(Path('geometry_sandbox/cad_worker_a6000.py')),held_out_fit_excluded=True))
    bridge=cp.sandbox()
    state('render')
    def one(row):
        sid=row['id']
        path=OUT/'records'/(sid+'.json')
        code=training_code(row)
        cache=STORE/(sid+'.npz')
        if not path.exists():
            rgb=query(row)[1]
            try:
                ret=bridge.sandbox_run(dict(exec_render=True,code=code,render_views=True,audit_projection=True,
                    cand_timeout=90),timeout=135)
            except bridge.OCCTCandidateError:
                ret={}
            meta=dict(id=sid,source=rgb,code=sha(code),ok=False)
            if ret.get('ok') and ret['report']['valid_single']:
                imgs=[cv2.imdecode(np.frombuffer(base64.b64decode(x),np.uint8),cv2.IMREAD_COLOR) for x in ret['pngs_b64']]
                native=np.stack([cv2.imread(f,cv2.IMREAD_COLOR) for f in row['images']])
                synth=np.stack(imgs)
                assert synth.shape==native.shape==(8,256,256,3)
                a=cp.image_boxes(row['images'])
                b=np.asarray(ret['report']['boxes'])
                dims=np.asarray(ret['report']['dimensions'])
                with cache.with_suffix('.tmp').open('wb') as f:
                    np.savez_compressed(f,real=native,synth=synth,boxes=b,dims=dims,target=a)
                cache.with_suffix('.tmp').replace(cache)
                meta.update(ok=True,sha=digest(cache),origin=a.tolist(),boxes=b.tolist(),dims=dims.tolist())
            pin(path,meta)
        rec=read(path)
        assert rec['id']==sid and rec['code']==sha(code)
        if rec['ok']:assert digest(cache)==rec['sha']
        return rec
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(one,eligible))
    pin(OUT/'sealed.json',rows)
    state('complete',valid=sum(x['ok'] for x in rows))


if __name__=='__main__':
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(parents=True,exist_ok=True)
    STORE.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'sealed.json').exists():
            try:fetch()
            except Exception:
                state('attention_required')
                raise

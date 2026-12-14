"""Offline orientation ablation on locked development candidates only."""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
from bench_manifest import RUN,MAN,read,lines,digest,publish,write
from evo_search import Search
from camera_symmetry import rank
from vista_judge import describe

OUT=RUN/'diagnostics/pose'
K6=RUN/'diagnostics/dev_k6'
ARM=RUN/'bench/base'


def corrected(code, action):
    extras=[]
    if action['mirror_x']: extras.append("result = result.mirror('YZ')")
    if action['mirror_z']: extras.append("result = result.mirror('XY')")
    if action['z_deg']: extras.append("result = result.rotate((0,0,0),(0,0,1),%d)"%action['z_deg'])
    return code.rstrip()+'\n'+'\n'.join(extras)


def mask8(paths):
    assert len(paths)==8
    return np.stack([describe(p)[0] for p in paths])


def screen(sid, row, search):
    p=K6/'sealed'/(sid+'.json')
    sealed=read(p)
    k=sealed['choice']['v2']
    rec=dict(id=sid,original=k,accepted=False)
    if k is not None:
        path=ARM/'A'/sid/f'a{k}.json'
        assert digest(path)==sealed['hashes'][k]
        original=read(path)
        best=rank(mask8(row['images']),mask8(original['rendered']))[0]
        rec.update(before_sil=original['sil'],before_j=original['judge_score'],pose=best)
        if best['sil']>original['sil']+.03:
            code=corrected(original['code'],best)
            trial=search.inspect(row,{'code':code},False)
            rec.update(valid=trial['valid_single'],after_sil=trial.get('sil'),after_j=trial['judge_score'])
            if (trial['valid_single'] and trial['sil']>original['sil']+.03
                    and trial['judge_score']>original['judge_score']+.003):
                rec.update(accepted=True,code_sha256=hashlib.sha256(code.encode()).hexdigest())
    write(OUT/'selected'/(sid+'.json'),json.dumps(rec,sort_keys=True).encode(),True)
    return rec


def main():
    os.umask(0o077)
    rows={r['id']:r for r in lines(MAN/'image_dev.jsonl')}
    ids=sorted(f.stem for f in (K6/'sealed').glob('*.json'))
    assert ids and set(ids)<=rows.keys() and len(rows)==60
    lock=read(RUN/'stage0_judge_release.json')
    assert digest(RUN/'stage0_judge_release.json')==read(ARM/'blind_protocol.json')['weights']
    sources={f:digest(Path(f)) for f in ['dev_orientation.py','camera_symmetry.py','vista_judge.py','judge_v2.py','evo_search.py']}
    write(OUT/'protocol.json',json.dumps(sources,sort_keys=True).encode(),True)
    search=Search(SimpleNamespace(model='qwen4-35b',run=OUT),lock['weights'],lock['tau_sil'])
    search.render_cache=search.render_cache/'pose'
    with ThreadPoolExecutor(max_workers=4) as pool:
        choices=list(pool.map(lambda i:screen(i,rows[i],search),ids))
    print('sealed',len(choices),'accepted',sum(o['accepted'] for o in choices),flush=True)
    sys.path.append('/data/lzh/sim_sft_v1')
    import phase1 as p1
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    def measure(o):
        sid=o['id']
        if o['original'] is None: return dict(**o,before=0.,after=0.)
        original=ARM/'A'/sid/("a%d.json"%o['original'])
        key=digest(original)
        ref=refs[sid]
        baseline=read(K6/'occt'/sid/(key+'.json'))
        assert baseline['ref']==ref['step_sha256']
        before=baseline['iou'] if baseline['valid_single'] else 0.
        if not o['accepted']:return dict(**o,before=before,after=before)
        step=Path(ref['step_path'])
        assert step.resolve()==Path('/data/lzh/rsi/readonly_eval/splits/dev_steps')/(sid+'.step')
        assert digest(step)==ref['step_sha256']
        code=corrected(read(original)['code'],o['pose'])
        assert hashlib.sha256(code.encode()).hexdigest()==o['code_sha256']
        p=OUT/'occt'/sid/(o['code_sha256']+'.json')
        if not p.exists():
            score=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',base64.b64encode(step.read_bytes()).decode())
            if score.get('status')=='scoring_timeout': raise RuntimeError('Incomplete orientation evaluation '+sid)
            publish(p,score)
        score=read(p)
        return dict(**o,before=before,after=score['iou_paper_normalized'] if score['valid_single'] else 0.)
    with ThreadPoolExecutor(max_workers=4) as pool:
        cases=list(pool.map(measure,choices))
    means={k:float(np.mean([r[k] for r in cases])) for k in ['before','after']}
    print('means',means)
    publish(OUT/('report_%02d.json'%len(ids)),dict(n=len(ids),means=means,cases=cases,protocol=digest(OUT/'protocol.json'),
            scope='Exploratory Dev-Evolve. Six complete at K6 audit, A winner only. 16 poses screened, 1 rerender at most.'))

if __name__=='__main__':
    main()

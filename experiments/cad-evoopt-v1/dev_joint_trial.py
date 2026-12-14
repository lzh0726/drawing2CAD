"""Use only previously committed development A winners. Scores are computed after prediction."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import base64
import json
import os
import statistics
import sys
from bench_manifest import RUN, MAN, digest, read, publish, lines, write
from evo_search import Search
from joint_c import tune

ROOT=RUN/'diagnostics/joint_dimensions'
K6=RUN/'diagnostics/dev_k6'
A=RUN/'bench/base/A'


def main():
    os.umask(0o077)
    dev={r['id']:r for r in lines(MAN/'image_dev.jsonl')}
    config=RUN/'stage0_judge_release.json'
    assert len(dev)==60 and digest(config)==read(A.parent/'blind_protocol.json')['weights']
    j=read(config)
    search=Search(SimpleNamespace(model='qwen4-35b',run=ROOT),j['weights'],j['tau_sil'])
    search.render_cache=search.render_cache/'joint'
    paths=['size_slots.py','joint_c.py','dev_joint_trial.py','evo_search.py','vista_judge.py','judge_v2.py']
    proto={name:digest(Path(name)) for name in paths}
    cohort=ROOT/'plan.json'
    if not cohort.exists():
        ids={p.stem:digest(p) for p in sorted((K6/'sealed').glob('*.json'))}
        assert len(ids)==21 and ids.keys()<=dev.keys()
        write(cohort,json.dumps(dict(ids=ids,hashes=proto),sort_keys=True).encode(),True)
    manifest=read(cohort)
    assert manifest['hashes']==proto
    ids=manifest['ids']

    def run(sid):
        receipt=K6/'sealed'/(sid+'.json')
        assert digest(receipt)==ids[sid]
        sealed=read(receipt)
        files=[A/sid/f'a{i}.json' for i in range(6)]
        assert sealed['hashes']==[digest(f) for f in files]
        out=ROOT/'selected'/(sid+'.json')
        if out.exists():return
        selected=sealed['choice']['v2']
        first=read(files[selected])
        floor=max(read(files[sealed['choice']['silhouette']])['sil']-j['tau_sil'],first['sil']-.02)
        best,trials=tune(search,dev[sid],first,floor)
        assert best['valid_single'] and len(trials)<=32 and best['sil']>=max(first['sil']-.015,floor)
        publish(out,dict(id=sid,before_hash=sealed['hashes'][selected],code=best['code'],trials=trials,
                         old_j=first['judge_score'],new_j=best['judge_score'],changed=best['code']!=first['code']))

    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(run,ids))
    print('sealed',len(ids),flush=True)
    # Only now can the scoring side access a reference STEP.
    sys.path.append('/data/lzh/sim_sft_v1')
    import phase1 as p1
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    def assess(sid):
        r=read(ROOT/'selected'/(sid+'.json'))
        old=read(K6/'occt'/sid/(r['before_hash']+'.json'))
        assert old['ref']==refs[sid]['step_sha256'] and old['valid_single']
        after=old['iou']
        if r['changed']:
            st=Path('/data/lzh/rsi/readonly_eval/splits/dev_steps')/(sid+'.step')
            assert st.resolve()==st and digest(st)==old['ref']
            p=ROOT/'occt'/(sid+'.json')
            if not p.exists():
                m=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+r['code']+'\n```',base64.b64encode(st.read_bytes()).decode())
                if m.get('status')=='scoring_timeout':raise RuntimeError('Unresolved trial score '+sid)
                publish(p,m)
            after=read(p)['iou_paper_normalized'] if read(p)['valid_single'] else 0.
        return dict(id=sid,before=old['iou'],after=after,delta=after-old['iou'],probes=len(r['trials']),
                    accepted=sum(t['accepted'] for t in r['trials']),accepted_joint=sum(t['accepted'] and t['kind']=='joint' for t in r['trials']),
                    delta_j=r['new_j']-r['old_j'])
    with ThreadPoolExecutor(max_workers=6) as pool:
        pairs=list(pool.map(assess,ids))
    means={key:statistics.mean(c[key] for c in pairs) for key in ['before','after','delta','delta_j']}
    publish(ROOT/'report.json',dict(n=len(ids),means=means,cases=pairs,plan_sha256=digest(cohort),
            scope='Retrospective development only. Same A winner, different slot extraction and 32-probe optimizer. No B or model calls.'))
    print(means,flush=True)

if __name__=='__main__':
    main()

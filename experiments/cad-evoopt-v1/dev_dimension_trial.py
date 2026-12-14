"""Isolate coverage of late dimensions on already committed A winners. CPU only."""
import base64
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from bench_manifest import RUN, MAN, digest, read, write, lines, publish
from evo_geometry import dimensions
from evo_search import Search
from balanced_c import tune

ROOT=RUN/'diagnostics/dimension_coverage'
SOURCE=RUN/'diagnostics/dev_k6/sealed'
A=RUN/'bench/base/A'


def main():
    os.umask(0o077)
    rows={r['id']:r for r in lines(MAN/'image_dev.jsonl')}
    assert len(rows)==60
    lock=read(RUN/'stage0_judge_release.json')
    search=Search(SimpleNamespace(run=ROOT, model='qwen4-35b'),lock['weights'],lock['tau_sil'])
    search.render_cache=search.render_cache/'dimension_ablation'
    plan=ROOT/'cohort.json'
    sources={p:digest(Path(p)) for p in ['evo_search.py','evo_geometry.py','judge_v2.py','vista_judge.py',
                                        'balanced_c.py','dev_dimension_trial.py']}
    if not plan.exists():
        chosen={}
        prefix=search.preamble+'\n\n'
        for f in sorted(SOURCE.glob('*.json')):
            r=read(f)
            sid=r['id']
            assert sid in rows and f.stem==sid
            k=r['choice']['v2']
            if k is None: continue
            code=read(A/sid/f'a{k}.json')['code']
            helper=len(prefix.splitlines()) if search.preamble and code.startswith(prefix) else 0
            count=len(dimensions(code,helper))
            if count>=5:
                chosen[sid]={'dimensions':count,'sealed_sha256':digest(f)}
        assert chosen
        write(plan,json.dumps(dict(cohort=chosen,sources=sources,scope='Dev-only A winners with >=5 eligible parameters. No B step. No GPU requests.'),sort_keys=True).encode(),True)
    protocol=read(plan)
    assert protocol['sources']==sources
    cohort=protocol['cohort']
    print('cases',len(cohort),flush=True)
    def search_case(sid):
        assert sid in rows and digest(SOURCE/(sid+'.json'))==cohort[sid]['sealed_sha256']
        r=read(SOURCE/(sid+'.json'))
        paths=[A/sid/f'a{k}.json' for k in range(6)]
        assert [digest(p) for p in paths]==r['hashes']
        first=read(paths[r['choice']['v2']])
        floor=max(read(paths[r['choice']['silhouette']])['sil']-lock['tau_sil'],first['sil']-.02)
        for name,fn in [('original',Search.tune),('balanced',tune)]:
            p=ROOT/'choices'/sid/(name+'.json')
            if p.exists(): continue
            best,trials=fn(search,rows[sid],first,floor)
            assert len(trials)<=32 and best['valid_single'] and best['sil']>=max(floor,first['sil']-.015)
            code=best['code']
            publish(p,dict(winner=code,sha256=hashlib.sha256(code.encode()).hexdigest(),
                           trials=len(trials),accepted=sum(t['accepted'] for t in trials),
                           score=best['judge_score'],sil=best['sil'],audit=trials))
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(search_case,cohort))
    # Both arms are fixed for every case before the frozen scorer is imported.
    sys.path.append('/data/lzh/sim_sft_v1')
    import phase1 as p1
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    def score_case(sid):
        step=Path('/data/lzh/rsi/readonly_eval/splits/dev_steps')/(sid+'.step')
        assert step.resolve()==step and digest(step)==refs[sid]['step_sha256']
        truth=base64.b64encode(step.read_bytes()).decode()
        r=read(SOURCE/(sid+'.json'))
        initial=read(A/sid/("a%d.json"%r['choice']['v2']))
        cases={'initial':initial['code']}
        for arm in ['original','balanced']:
            cases[arm]=read(ROOT/'choices'/sid/(arm+'.json'))['winner']
        metrics={}
        for name,code in cases.items():
            p=ROOT/'occt'/sid/(hashlib.sha256(code.encode()).hexdigest()+'.json')
            if not p.exists():
                m=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',truth)
                if m.get('status')=='scoring_timeout': raise RuntimeError('Unresolved timeout '+sid)
                publish(p,m)
            metrics[name]=read(p)['iou_paper_normalized']
        return dict(id=sid,dimensions=cohort[sid]['dimensions'],**metrics)
    with ThreadPoolExecutor(max_workers=6) as pool:
        summary=list(pool.map(score_case,cohort))
    means={k:float(np.mean([s[k] for s in summary])) for k in ('initial','original','balanced')}
    publish(ROOT/'report.json',dict(status='completed',n=len(summary),scope=protocol['scope'],means=means,
                                    cases=summary,cohort_sha256=digest(plan)))
    print('completed',len(summary),means,flush=True)

if __name__=='__main__':
    main()

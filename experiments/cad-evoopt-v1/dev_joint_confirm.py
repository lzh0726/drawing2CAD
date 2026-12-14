"""Confirm the unchanged joint size search on the 39 development parts outside the pilot."""
import base64
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from bench_manifest import RUN, MAN, digest, lines, publish, read, write
from dev_joint_trial import A, K6, ROOT as PILOT, Search, tune


def main():
    os.umask(0o077)
    root = PILOT.with_name('joint_confirm')
    plan = read(PILOT/'plan.json')
    assert all(digest(Path(p)) == sha for p, sha in plan['hashes'].items())
    release = RUN/'stage0_judge_release.json'
    assert digest(release) == read(A.parent/'blind_protocol.json')['weights']
    dev = {r['id']:r for r in lines(MAN/'image_dev.jsonl')}
    ids = {i:digest(K6/'sealed'/(i+'.json')) for i in sorted(dev.keys()-plan['ids'].keys())}
    assert len(dev)==60 and len(plan['ids'])==21 and len(ids)==39
    protocol = dict(ids=ids, pilot=digest(PILOT/'plan.json'), policy=digest(release),
                    script=digest(Path(__file__)), max_probes=32)
    write(root/'plan.json',json.dumps(protocol,sort_keys=True).encode(),immutable=True)
    j = read(release)
    search = Search(SimpleNamespace(model='qwen4-35b',run=root),j['weights'],j['tau_sil'])
    search.render_cache = search.render_cache/'joint_confirm'

    def predict(sid):
        out = root/'selected'/(sid+'.json')
        seal = K6/'sealed'/(sid+'.json')
        assert digest(seal)==ids[sid]
        row = read(seal)
        paths = [A/sid/f'a{k}.json' for k in range(6)]
        assert [digest(p) for p in paths]==row['hashes']
        if out.exists():
            return
        k = row['choice']['v2']
        first = read(paths[k])
        floor = max(read(paths[row['choice']['silhouette']])['sil']-j['tau_sil'],first['sil']-.02)
        best,trials = tune(search,dev[sid],first,floor)
        assert best['valid_single'] and len(trials)<=32 and best['sil']>=max(first['sil']-.015,floor)
        publish(out,dict(before_hash=row['hashes'][k],code=best['code'],trials=trials,
                         delta_j=best['judge_score']-first['judge_score'],changed=best['code']!=first['code']))

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(predict,ids))
    print('sealed',len(ids),flush=True)
    sys.path.append('/data/lzh/sim_sft_v1')
    import phase1 as p1
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs = {r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}

    def score(sid):
        x = read(root/'selected'/(sid+'.json'))
        old = read(K6/'occt'/sid/(x['before_hash']+'.json'))
        assert old['ref']==refs[sid]['step_sha256'] and old['valid_single']
        after = old['iou']
        if x['changed']:
            st = Path('/data/lzh/rsi/readonly_eval/splits/dev_steps')/(sid+'.step')
            assert st.resolve()==st and digest(st)==old['ref']
            cache = root/'occt'/(sid+'.json')
            if not cache.exists():
                m = p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+x['code']+'\n```',
                                        base64.b64encode(st.read_bytes()).decode())
                if m.get('status')=='scoring_timeout':
                    raise RuntimeError('Unresolved confirmation score '+sid)
                publish(cache,m)
            m = read(cache)
            after = m['iou_paper_normalized'] if m['valid_single'] else 0.
        return dict(id=sid,before=old['iou'],after=after,delta=after-old['iou'],
                    probes=len(x['trials']),delta_j=x['delta_j'])

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(score,ids))
    first = read(PILOT/'report.json')['cases']
    assert {r['id'] for r in first}==set(plan['ids']) and len(first)==21
    def stats(cases):
        diffs = np.array([r['delta'] for r in cases])
        means = np.random.default_rng(42).choice(diffs,(10000,len(cases))).mean(1)
        return dict(n=len(cases),before=float(np.mean([r['before'] for r in cases])),
                    after=float(np.mean([r['after'] for r in cases])),delta=float(diffs.mean()),
                    ci95=np.quantile(means,[.025,.975]).tolist(),gain=int(sum(diffs>1e-6)),
                    hurt=int(sum(diffs< -1e-6)),probes=sum(r['probes'] for r in cases))
    result = dict(confirmation=stats(rows),combined_dev=stats(first+rows),cases=rows,
                  pilot_sha256=digest(PILOT/'report.json'),plan_sha256=digest(root/'plan.json'))
    publish(root/'report.json',result)
    print(result['confirmation'],result['combined_dev'],flush=True)


if __name__=='__main__':
    main()

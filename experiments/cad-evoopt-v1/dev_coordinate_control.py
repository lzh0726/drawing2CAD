"""Replay the registered coordinate search on the same 39 A winners as joint_confirm."""
import base64
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from bench_manifest import MAN, RUN, digest, lines, publish, read, write
from dev_joint_trial import A, K6, Search


def main():
    os.umask(0o077)
    root = RUN/'diagnostics/coordinate_control'
    src = root.with_name('joint_confirm')/'plan.json'
    plan = read(src)
    dev = {r['id']:r for r in lines(MAN/'image_dev.jsonl')}
    ids = plan['ids']
    assert len(dev)==60 and len(ids)==39 and ids.keys() <= dev.keys()
    pilot = root.with_name('joint_dimensions')/'plan.json'
    assert digest(pilot)==plan['pilot'] and ids.keys()==dev.keys()-read(pilot)['ids'].keys()
    release = RUN/'stage0_judge_release.json'
    assert digest(release)==plan['policy']==read(A.parent/'blind_protocol.json')['weights']
    files = read(RUN/'installation.json')['sha256']
    for name in ['evo_search.py','evo_geometry.py','vista_judge.py','judge_v2.py']:
        assert digest(Path(name))==files[name]
    protocol = dict(confirmation=digest(src),script=digest(Path(__file__)),source=files,
                    candidate='Stage A v2',algorithm='Search.tune',max_probes=32)
    write(root/'plan.json',json.dumps(protocol,sort_keys=True).encode(),immutable=True)
    j = read(release)
    search = Search(SimpleNamespace(model='qwen4-35b',run=root),j['weights'],j['tau_sil'])
    search.render_cache = search.render_cache/'coordinate_control'

    def predict(sid):
        f = K6/'sealed'/(sid+'.json')
        assert digest(f)==ids[sid]
        row = read(f)
        out = root/'selected'/(sid+'.json')
        if out.exists():
            return
        paths = [A/sid/f'a{k}.json' for k in range(6)]
        assert [digest(p) for p in paths]==row['hashes']
        k = row['choice']['v2']
        first = read(paths[k])
        floor = max(read(paths[row['choice']['silhouette']])['sil']-j['tau_sil'],first['sil']-.02)
        best,trials = search.tune(dev[sid],first,floor)
        assert best['valid_single'] and len(trials)<=32 and best['sil']>=max(floor,first['sil']-.015)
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
                    raise RuntimeError('Unresolved coordinate score '+sid)
                publish(cache,m)
            m = read(cache)
            after = m['iou_paper_normalized'] if m['valid_single'] else 0.
        return dict(id=sid,before=old['iou'],after=after,delta=after-old['iou'],
                    probes=len(x['trials']),delta_j=x['delta_j'])

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(score,ids))
    publish(root/'report.json',dict(cases=rows,n=len(rows),plan_sha256=digest(root/'plan.json')))
    print('scored',len(rows),flush=True)


if __name__=='__main__':
    main()

from bench_manifest import RUN, SIM, MAN, read, lines, digest, publish
from pathlib import Path
"""Equal-cost dev-only comparison of the sealed Stage C trajectory with balanced local moves."""
import base64
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from bench_manifest import write
from balanced_c import tune
from evo_geometry import dimensions
from evo_search import Search

ARM=RUN/'bench/base'
ROOT=RUN/'diagnostics/dev_c_coverage'
PILOT=RUN/'diagnostics/dimension_coverage'
SEAL=RUN/'diagnostics/dev_c_budget/sealed.json'
WEIGHTS=RUN/'stage0_judge_release.json'
NORM='iou_paper_normalized'


def sha(code):
    return hashlib.sha256(code.encode()).hexdigest()


def freeze():
    source=read(SEAL)
    assert digest(SEAL)=='2e08147f962652774f640ec39dfec63c9f0937e8eb483718fdbdab96981a920e'
    assert source['blind']==digest(ARM/'blind_protocol.json')
    assert read(ARM/'blind_protocol.json')['weights']==digest(WEIGHTS)
    phase=read(PILOT/'cohort.json')
    for name,stamp in phase['sources'].items():
        assert digest(Path(name))==stamp
    dev={x['id']:x for x in lines(MAN/'image_dev.jsonl')}
    assert len(dev)==60 and dev.keys()=={x['id'] for x in source['cases']}
    cohort={x['id']:x for x in source['cases'] if x['n_params']>4}
    assert len(cohort)==37 and len(phase['cohort'])==11 and phase['cohort'].keys()<=cohort.keys()
    assert all(x['counts']==[18,7,7] and x['n_touched']==4 for x in cohort.values())
    for sid,x in cohort.items():
        for st in ('B','C'):
            assert digest(ARM/st/sid/'winning.json')==x['hash_'+st]
    plan=dict(source=digest(SEAL),script=digest(Path(__file__)),pilot_sha256=digest(PILOT/'cohort.json'),
              primary=sorted(cohort.keys()-phase['cohort'].keys()),pilot=sorted(phase['cohort']),
              controls='Same B origin, identical 18 probes then 14 balanced probes. Keep C for remaining 23.',
              metric=NORM,weights=digest(WEIGHTS),algorithm=digest(Path('balanced_c.py')))
    write(ROOT/'plan.json',json.dumps(plan,sort_keys=True).encode(),immutable=True)
    return dev,cohort,plan


def predict(dev,cohort,plan):
    judge=read(WEIGHTS)
    search=Search(SimpleNamespace(run=ROOT,model='qwen4-35b'),judge['weights'],judge['tau_sil'])
    search.render_cache=search.render_cache/'dev_c_coverage'

    def one(sid):
        dest=ROOT/'selected'/(sid+'.json')
        spec=cohort[sid]
        if dest.exists():
            assert read(dest)['plan']==digest(ROOT/'plan.json')
            return
        b=read(ARM/'B'/sid/'winning.json')
        first=b['winner']
        assert first['valid_single'] and sha(first['code'])==spec['cuts']['B']
        original=read(ARM/'C'/sid/'winning.json')['parameter_trials']
        memo={r['code_sha256']:r for r in original}
        if sid in plan['pilot']:
            prev=read(PILOT/'choices'/sid/'balanced.json')
            for r in prev['audit']:
                memo.setdefault(r['code_sha256'],r)
        reused=[]
        def inspect(row,item,allow_finish):
            assert not allow_finish and row['id']==sid
            key=sha(item['code'])
            if key in memo:
                reused.append(key)
                return {**item,**{k:memo[key][k] for k in ('valid_single','judge_score','sil')}}
            return search.inspect(row,item,allow_finish=False)
        proxy=SimpleNamespace(preamble=search.preamble,inspect=inspect)
        winner,trials=tune(proxy,dev[sid],first,b['sil_floor'])
        assert len(trials)==len(set(t['code_sha256'] for t in trials))==32
        assert trials[:18]==original[:18] and len(reused)>=18
        prefix=search.preamble+'\n\n'
        helper=len(prefix.splitlines()) if search.preamble and first['code'].startswith(prefix) else 0
        params=dimensions(first['code'],helper)
        assert len(params)==spec['n_params']
        for j,(_,base,tag) in enumerate(params[3:]):
            pair=trials[18+2*j:20+2*j]
            assert all(t['parameter']==tag for t in pair) and [t['value'] for t in pair]==[base*.90,base*1.10]
        cur=first
        best=sha(first['code'])
        for t in trials:
            accepted=(t['valid_single'] and t['judge_score']>cur['judge_score']+.002
                      and t['sil']>=max(b['sil_floor'],first['sil']-.015,cur['sil']-.015))
            assert t['accepted']==accepted
            if accepted:
                cur=t
                best=t['code_sha256']
        assert winner['valid_single'] and sha(winner['code'])==best
        publish(dest,dict(id=sid,plan=digest(ROOT/'plan.json'),code=winner['code'],key=best,
                          reused=len(reused),trials=trials,n_params=len(params),pilot=sid in plan['pilot']))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(one,plan['primary']+plan['pilot']))
    sealed={sid:digest(ROOT/'selected'/(sid+'.json')) for sid in cohort}
    write(ROOT/'choices.json',json.dumps(sealed,sort_keys=True).encode(),immutable=True)
    print('coverage sealed',len(sealed),flush=True)


def score(cohort):
    sys.path.append('/data/lzh/sim_sft_v1')
    import phase1 as p1
    scorer=''.join(digest(p1.LEGACY/file) for file in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert scorer==read(RUN/'stageB_metrics.json')['scoring_implementation']
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    sealed=read(ROOT/'choices.json')
    assert sealed.keys()==cohort.keys()<=refs.keys()
    def one(sid):
        f=ROOT/'selected'/(sid+'.json')
        assert digest(f)==sealed[sid]
        x=read(f)
        assert x['id']==sid and x['key']==sha(x['code'])
        step=Path('/data/lzh/rsi/readonly_eval/splits/dev_steps')/(sid+'.step')
        assert step==step.resolve()==Path(refs[sid]['step_path']) and digest(step)==refs[sid]['step_sha256']
        key=sha(refs[sid]['step_sha256']+scorer+x['code'])+'.json'
        dest=ROOT/'occt'/key
        found=next((p for p in [RUN/'scoring_cache'/key,SEAL.parent/'occt'/key,dest] if p.is_file()),None)
        if found:
            m=read(found)
        else:
            m=p1.transport.metric(p1.runtime,p1.bridge,'\x60\x60\x60python\n'+x['code']+'\n\x60\x60\x60',base64.b64encode(step.read_bytes()).decode())
            if m.get('status')!='scoring_timeout': publish(dest,m)
        if m.get('status')=='scoring_timeout':return dict(id=sid,timeout=True)
        assert m['valid_single'] and 0<=m[NORM]<=1
        return dict(id=sid,pilot=x['pilot'],n_params=x['n_params'],trials=len(x['trials']),balanced=m[NORM],
                    reused=x['reused'],changed=x['key']!=cohort[sid]['cuts']['C'])
    with ThreadPoolExecutor(max_workers=4) as pool:
        scores=list(pool.map(one,sorted(cohort)))
    status='unresolved_timeout' if any(x.get('timeout') for x in scores) else 'completed'
    publish(ROOT/'coverage_scores.json',dict(status=status,split='dev',scorer=scorer,seal_sha256=digest(SEAL),
            plan_sha256=digest(ROOT/'plan.json'),choices_sha256=digest(ROOT/'choices.json'),cases=scores))
    print(status,len(scores),flush=True)


if __name__=='__main__':
    os.umask(0o077)
    dev,cohort,plan=freeze()
    if sys.argv[1:]==['--run']:
        predict(dev,cohort,plan)
        score(cohort)


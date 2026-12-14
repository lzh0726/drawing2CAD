from bench_manifest import RUN, SIM, MAN, read, lines, digest, publish
from pathlib import Path
"""Replay only the frozen dev C trajectory. No inference, optimization or new renders."""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import sys
from bench_manifest import write
from evo_geometry import dimensions, prescribe
from evo_search import settings

ARM=RUN/'bench/base'
OUT=RUN/'diagnostics/dev_c_budget'
NORM='iou_paper_normalized'


def sha(code):
    return hashlib.sha256(code.encode()).hexdigest()


def reconstruct(b,c,preamble):
    start=b['winner']
    original=start['code']
    assert start['valid_single'] and c['winner']['valid_single']
    assert start['total_completion_tokens']==c['winner']['total_completion_tokens']
    assert start['source_response']==c['winner']['source_response']
    helper=len((preamble+'\n\n').splitlines()) if preamble and original.startswith(preamble+'\n\n') else 0
    params=dimensions(original,helper)
    history=c['parameter_trials']
    assert len(history)<=32 and len(params)<=8
    state=start
    values={}
    touched=set()
    seen={original}
    accepted={sha(original):original}
    counts=[0]*3
    kept=[0]*3
    cuts={'B':sha(original)}

    def visit(slot,value,phase):
        nonlocal state,values
        proposed={**values,slot:value}
        code=prescribe(original,proposed,helper)
        if code in seen: return
        seen.add(code)
        rec=history[sum(counts)]
        assert rec['code_sha256']==sha(code) and rec['parameter']==params[slot][2] and rec['value']==value
        good=(rec['valid_single'] and rec['judge_score']>state['judge_score']+.002
              and rec['sil']>=max(b['sil_floor'],start['sil']-.015,state['sil']-.015))
        assert rec['accepted']==good
        counts[phase]+=1
        touched.add(slot)
        if good:
            state,values=rec,proposed
            accepted[sha(code)]=code
            kept[phase]+=1

    for slot,(_,v,_) in enumerate(params[:3]):
        for m in (.75,.85,.92,1.08,1.18,1.3):
            visit(slot,v*m,0)
    cuts['coarse']=next(reversed(accepted))
    for phase,delta,limit,label in [(1,.10,25,'ten'),(2,.04,32,'C')]:
        for slot,(_,v,_) in enumerate(params):
            center=values.get(slot,v)
            for k in (-1,1):
                if sum(counts)<limit:visit(slot,center*(1+k*delta),phase)
        cuts[label]=next(reversed(accepted))
    assert sum(counts)==len(history) and cuts['C']==sha(c['winner']['code'])
    assert len(accepted)==sum(kept)+1 and state['judge_score']==c['winner']['judge_score']
    info=dict(n_params=len(params),n_touched=len(touched),counts=counts,accepted=kept,
              j_gain=state['judge_score']-start['judge_score'],cuts=cuts,path=list(accepted))
    return info,accepted


def freeze():
    blind=ARM/'blind_protocol.json'
    lock=read(blind)
    assert lock['search']==digest(Path('evo_search.py')) and lock['geometry']==digest(Path('evo_geometry.py'))
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    ids=sorted(x['id'] for x in lines(MAN/'image_dev.jsonl'))
    splits=Path('/data/lzh/rsi/readonly_eval/splits')
    assert len(ids)==len(set(ids))==60 and set(ids)=={x['id'] for x in lines(splits/'dev_evolve.jsonl')}
    preamble=settings('qwen4-35b')[1]
    records=[]
    for sid in ids:
        bf,cf=[ARM/s/sid/'winning.json' for s in ('B','C')]
        if not cf.is_file(): continue
        b,c=read(bf),read(cf)
        assert b['winner']['id']==c['winner']['id']==sid
        info,codes=reconstruct(b,c,preamble)
        records.append((dict(id=sid,hash_B=digest(bf),hash_C=digest(cf),**info),codes))
    info=[x for x,codes in records]
    print('dev replay',len(info),'trials',sum(sum(x['counts']) for x in info),
          'touched',sum(x['n_touched'] for x in info),'available',sum(x['n_params'] for x in info),
          'accepted',sum(sum(x['accepted']) for x in info),flush=True)
    if len(records)==60:
        manifest=dict(blind=digest(blind),script=digest(Path(__file__)),cases=info)
        write(OUT/'sealed.json',json.dumps(manifest,sort_keys=True).encode(),immutable=True)
    return records


def score(records):
    sys.path.append('/data/lzh/sim_sft_v1')
    import phase1 as p1
    scorer=''.join(digest(p1.LEGACY/p) for p in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    report=read(RUN/'stageB_metrics.json')
    assert report['scoring_implementation']==scorer and report['sealed_sha256']==digest(ARM/'B/sealed.json')
    base={x['id']:x for x in read(ARM/'metrics/B_cases.json') if x['split']=='dev'}
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    assert set(base)==set(refs)=={x['id'] for x,_ in records} and len(records)==60

    def case(pair):
        x,codes=pair
        sid=x['id']
        ref=refs[sid]
        step=Path('/data/lzh/rsi/readonly_eval/splits/dev_steps')/(sid+'.step')
        assert step.resolve()==step==Path(ref['step_path']) and digest(step)==ref['step_sha256']
        assert not base[sid]['scoring_timeout'] and x['cuts']['B']==base[sid]['code_sha256']
        values={x['cuts']['B']:base[sid][NORM]}
        for key,code in codes.items():
            if key in values: continue
            name=sha(ref['step_sha256']+scorer+code)+'.json'
            shared=RUN/'scoring_cache'/name
            cache=OUT/'occt'/name
            if shared.is_file() or cache.is_file():
                metric=read(shared if shared.is_file() else cache)
            else:
                metric=p1.transport.metric(p1.runtime,p1.bridge,'\x60\x60\x60python\n'+code+'\n\x60\x60\x60',base64.b64encode(step.read_bytes()).decode())
                if metric.get('status')!='scoring_timeout': publish(cache,metric)
            if metric.get('status')=='scoring_timeout': return {'id':sid,'unresolved':key}
            assert metric['valid_single'] and 0<=metric[NORM]<=1
            values[key]=metric[NORM]
        return {**x,**{label:values[key] for label,key in x['cuts'].items()},
                'peak':max(values.values()),'ordered_scores':[values[h] for h in x['path']]}

    with ThreadPoolExecutor(max_workers=4) as pool:
        cases=list(pool.map(case,records))
    pending=sum('unresolved' in c for c in cases)
    result=dict(status='unresolved_timeout' if pending else 'completed',split='dev',n=60,scorer=scorer,
                seal_sha256=digest(OUT/'sealed.json'),cases=cases)
    publish(OUT/'dev_c_budget.json',result)
    print(result['status'],pending,flush=True)


if __name__=='__main__':
    os.umask(0o077)
    records=freeze()
    if len(records)==60 and sys.argv[1:]==['--score']: score(records)


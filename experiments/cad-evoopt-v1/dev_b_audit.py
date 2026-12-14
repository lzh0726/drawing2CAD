"""Dev-Evolve only. Freeze both rounds of B before retrospective geometry scoring."""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import sys

from bench_manifest import MAN, RUN, digest, lines, publish, read, write
from evo_search import accept_b, rank_key

ARM=RUN/'bench/base'
OUT=RUN/'diagnostics/dev_B'
SPLITS=Path('/data/lzh/rsi/readonly_eval/splits')
EPS=1e-6


def check(ok,message):
    if not ok: raise ValueError(message)


def sha(code):
    return hashlib.sha256(code.encode()).hexdigest()


def freeze_case(sid):
    hashes={}
    def load(stage,name):
        raw=(ARM/stage/sid/(name+'.json')).read_bytes()
        hashes[stage+'/'+name]=hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    a,b=load('A','winning'),load('B','winning')
    check(a['stage']=='A' and b['stage']=='B' and a['winner']['id']==b['winner']['id']==sid,'Wrong stage or ID')
    candidates={'A':a['winner']}
    eligible=['A']
    events=[]
    check(len(a['branches'])<=2 and bool(a['branches'])==a['winner']['valid_single'],'Unexpected branches')
    for i,branch in enumerate(a['branches']):
        current=f's{i}'
        candidates[current]=branch
        for rnd in (1,2):
            key=f'b{i}_{rnd}'
            rec=load('B',key)
            candidates[key]=rec['candidate']
            accepted=accept_b(candidates[current],candidates[key],a['sil_floor'])
            check(accepted==rec['accepted'],'B local gate mismatch: '+sid+'/'+key)
            events.append(dict(key=key,parent=current,round=rnd,accepted=accepted))
            if accepted: current=key
        if accept_b(candidates['A'],candidates[current],a['sil_floor']):
            eligible.append(current)
    chosen=min(eligible,key=lambda k:rank_key(candidates[k])) if len(eligible)>1 else 'A'
    for field in ('source_response','code','valid_single'):
        check(candidates[chosen][field]==b['winner'][field],'B global winner mismatch: '+sid)
    codes={k:c['code'] or '' for k,c in candidates.items()}
    spec=dict(id=sid,files=hashes,code_sha256={k:sha(v) for k,v in codes.items()},
              valid_single={k:bool(v['valid_single']) for k,v in candidates.items()},
              events=events,eligible=eligible,chosen=chosen)
    return spec,codes


def score_case(p1,scorer,ref,spec,codes):
    sid=spec['id']
    step=SPLITS/'dev_steps'/(sid+'.step')
    check(step==step.resolve()==Path(ref['step_path']),'Unexpected dev STEP path')
    raw=step.read_bytes()
    check(hashlib.sha256(raw).hexdigest()==ref['step_sha256'],'Reference changed')
    key_prefix=ref['step_sha256']+scorer
    scores={}
    for k,code in codes.items():
        if not spec['valid_single'][k]:
            scores[k]=0.
            continue
        key=sha(key_prefix+code)
        shared=RUN/'scoring_cache'/(key+'.json')
        local=OUT/'occt'/(key+'.json')
        if shared.exists() or local.exists():
            metric=read(shared if shared.exists() else local)
        else:
            metric=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',base64.b64encode(raw).decode())
            if metric.get('status')!='scoring_timeout': publish(local,metric)
        if metric.get('status')=='scoring_timeout':
            return dict(id=sid,timeout=k)
        scores[k]=metric['iou_paper_normalized'] if metric['valid_single'] else 0.
    return describe_case(spec,scores)


def describe_case(spec,scores):
    chosen=spec['chosen']
    a,b=scores['A'],scores[chosen]
    events=[]
    for e in spec['events']:
        k=e['key']
        delta=scores[k]-scores[e['parent']]
        events.append(dict(**e,iou=scores[k],delta_parent=delta,delta_B=scores[k]-b,
                           global_eligible=k in spec['eligible'],global_winner=k==chosen))
    best=max(['A']+[e['key'] for e in events],key=scores.get)
    return dict(id=spec['id'],A=a,B=b,delta=b-a,chosen=chosen,oracle=scores[best],
                best=best,missed=scores[best]-b,events=events)


def summarize(cases):
    def stats(d):
        return dict(n=len(d),gain=sum(x>EPS for x in d),hurt=sum(x< -EPS for x in d),
                    tie=sum(abs(x)<=EPS for x in d),net=sum(d),mean=mean(d) if d else None)
    events=[dict(id=c['id'],**e) for c in cases for e in c['events']]
    local={}
    for rnd in (1,2,None):
        local[rnd or 'both']={label:stats([e['delta_parent'] for e in events
            if e['accepted']==flag and (rnd is None or e['round']==rnd)])
            for label,flag in [('accepted',True),('rejected',False)]}
    missed=[dict(id=c['id'],key=c['best'],delta_B=c['missed'],winner=c['chosen'],
                 accepted=next(e['accepted'] for e in c['events'] if e['key']==c['best']))
            for c in cases if c['best']!='A' and c['missed']>EPS]
    return dict(means={k:mean(c[k] for c in cases) for k in ('A','B','oracle','missed')},
                global_B_minus_A=stats([c['delta'] for c in cases]),
                global_replacements=sum(c['chosen']!='A' for c in cases),
                global_regressions=sorted([dict(id=c['id'],key=c['chosen'],delta=c['delta'])
                                          for c in cases if c['delta']< -EPS],key=lambda x:x['delta'])[:10],
                local_trial_minus_parent=local,
                rejected_better=sorted([e for e in events if not e['accepted'] and e['delta_parent']>EPS],
                                       key=lambda e:-e['delta_parent'])[:10],
                accepted_worse=sorted([e for e in events if e['accepted'] and e['delta_parent']< -EPS],
                                      key=lambda e:e['delta_parent'])[:10],
                best_missed_revisions=sorted(missed,key=lambda x:-x['delta_B'])[:10])


def main():
    os.umask(0o077)
    ids=[r['id'] for r in lines(MAN/'image_dev.jsonl')]
    check(len(ids)==len(set(ids))==60 and set(ids)=={r['id'] for r in lines(SPLITS/'dev_evolve.jsonl')},
          'Expected exactly 60 frozen Dev-Evolve IDs')
    ready=sum(all((ARM/st/sid/'winning.json').is_file() for st in ('A','B')) for sid in ids)
    if ready!=60:
        print('waiting for A and B winners',ready,'/ 60')
        return
    protocol=ARM/'blind_protocol.json'
    check(read(protocol)['search']==digest(Path(__file__).with_name('evo_search.py')),'Gate code changed')
    frozen=[freeze_case(sid) for sid in ids]
    seal=OUT/'sealed.json'
    payload=dict(protocol=digest(protocol),audit=digest(Path(__file__)),cases=[spec for spec,_ in frozen])
    write(seal,json.dumps(payload,sort_keys=True).encode(),immutable=True)
    check(digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest'],'Reference index changed')
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    check(set(refs)==set(ids),'Dev reference index mismatch')
    sys.path.append('/data/lzh/sim_sft_v1')
    import phase1 as p1
    scorer=''.join(digest(p1.LEGACY/n) for n in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    with ThreadPoolExecutor(max_workers=4) as pool:
        cases=list(pool.map(lambda x:score_case(p1,scorer,refs[x[0]['id']],*x),frozen))
    pending=[c for c in cases if 'timeout' in c]
    report=dict(status='unresolved_timeout' if pending else 'completed',split='Dev-Evolve only',n=60,
                metric='iou_paper_normalized',oracle_scope='A winner plus all post-repair B revisions, non-single candidates get zero',
                seal_sha256=digest(seal),scorer=scorer,unresolved=pending,cases=cases)
    if not pending: report.update(summarize(cases))
    publish(OUT/'report_60.json',report)
    print(report['status'],report.get('means'),len(pending))


if __name__=='__main__':
    main()

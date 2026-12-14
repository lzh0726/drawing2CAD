"""Build a leak-checked native-reply corpus, smoke-test one adapter, then train and mount it."""
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from native_contract import ROOT, RUN, TRAIN_FILE, encode, file_sha, processor, save_json

HERE = Path(__file__).resolve().parent
LZH = Path('/data/lzh')
SIM = LZH / 'runs/sim_sft_v1'
LABEL = ROOT / 'native_labels'
WEIGHTS = ROOT / 'stage0_judge_release.json'
ENV = LZH / 'envs/vllm-venv/bin'
NORM = 'iou_paper_normalized'
ALIAS = 'qwen4-35b'
FENCE = re.compile(r'(```(?:python|py)?[^\S\n]*\n)(.*?)(\n```)', re.DOTALL | re.I)


def read(path):
    return json.loads(Path(path).read_bytes())


def rows(path):
    with Path(path).open(encoding='utf8') as f:
        return [json.loads(s) for s in f if s.strip()]


def lines(path, data):
    value = ''.join(json.dumps(r, ensure_ascii=False, allow_nan=False)+'\n' for r in data).encode()
    if path.exists():
        if path.read_bytes() != value:
            raise RuntimeError('Previous manifest differs from this run')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(value)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def training_pool():
    split, retr = read(SIM/'split_audit.json'), read(SIM/'retrieval_audit.json')
    check(split['status']==retr['status']=='passed' and not any(split['intersections'].values()), 'Invalid split audit')
    for p, expected in [(SIM/'D_sim.jsonl',retr['sim_sha256']), (SIM/'split_audit.json',retr['split_audit_sha256']),
                        (SIM/'phase1_cases.jsonl',split['phase1_cases_sha256']),
                        (SIM/'pool_candidates.jsonl',split['pool_candidates_sha256'])]:
        check(file_sha(p)==expected,'Historical split manifest changed')
    phase, directed = rows(SIM/'phase1_cases.jsonl'), rows(SIM/'D_sim.jsonl')
    in_pool = {r['id'] for r in rows(SIM/'pool_candidates.jsonl')}
    check(len(directed)==650 and all(r['id'] in in_pool and r['reference_status']=='valid' for r in directed),
          'Unexpected directed training set')
    mine = [r for r in phase if r['split']=='dev_mine']
    check(len(mine)==200,'Unexpected mining split')
    source = {r['id']:r for r in mine+directed}
    check(len(source)==850,'Duplicated training ID')
    dev = {r['id'] for r in phase if r['split']=='dev_evolve'}
    val_manifest = Path(split['val_manifest_path'])
    check(file_sha(val_manifest)==split['val_manifest_sha256'],'Validation ID evidence changed')
    val = {r['id'] for r in rows(val_manifest)}
    eval_manifest = ROOT/'manifests/image_val.jsonl'
    if eval_manifest.exists():
        check({r['id'] for r in rows(eval_manifest)}==val,'New and old validation IDs differ')
    # Only the existing cache ID index is needed. Never open sealed holdout assets.
    old = LZH/'runs/p0_vllm_test500_ops/revision2/before_cache_hashes.json'
    check(file_sha(old)==split['evidence_file_sha256'],'Sealed ID evidence changed')
    keys = read(old)['generations']
    test = set(keys['gen_000'])
    check(len(test)==500 and all(set(ids)==test for ids in keys.values()),'Inconsistent sealed ID evidence')
    for ids,key,n in [(dev,'dev_evolve',60),(val,'val_gate',60),(test,'test500',500)]:
        check(len(ids)==n and sha('\n'.join(sorted(ids)))==split['ids_sha256'][key] and not ids & source.keys(),
              'Training and evaluation IDs failed provenance checks')
    return source


def call(*args):
    subprocess.run([str(v) for v in args], check=True, cwd=HERE)


def service(mode, path=None):
    call(ENV/'python', HERE/'service.py',mode,*(['--path',path] if path else []))


def search(folder, stage, manifest):
    call(ENV/'python',HERE/'evo_search.py','--stage',stage,'--run',folder,'--manifest',manifest,
         '--model',ALIAS,'--weights',WEIGHTS)
    sealed = read(folder/stage/'sealed.json')
    check(sealed['model']==ALIAS and sealed['stage']==stage,'Unexpected teacher')
    indexed = {r['id']:r for r in sealed['rows']}
    check(len(indexed)==len(sealed['rows']) and set(indexed)=={x['id'] for x in rows(manifest)},
          'Incomplete frozen predictions')
    return indexed


def prior_score(row):
    f=SIM/('phase1' if 'split' in row else 'labels')
    f=f/row['id']/'gen_014'/'scored.json' if 'split' in row else f/'cases'/(row['id']+'.json')
    rec=read(f)
    check(rec['id']==row['id'] and rec['model']==ALIAS and rec['gen']=='gen_014','Unexpected historical teacher')
    stage=rec['stages']['final']
    s=stage.get('score') or {}
    return s.get(NORM,0.) if s.get('valid_single') and not stage['truncated'] else 0.


def geometry(case, winner):
    # Predictions have already been sealed for the entire training batch. Only this worker sees training STEP.
    if not winner['valid_single'] or winner['finish_reason']!='stop' or winner['truncated']:
        return {'valid_single':False,NORM:0.}
    key=sha(winner['code'] or '')
    step=Path(case['step_path']).resolve()
    check(step.is_relative_to(LZH) and not step.is_relative_to(LZH/'holdout') and file_sha(step)==case['step_sha256'],
          'Unexpected training reference')
    dest=LABEL/'scores'/case['id']/(key+'.json')
    if dest.exists():
        current=read(dest)
        check(current['code_sha256']==key and current['step_sha256']==case['step_sha256'],'Stale training score')
        return current['score']
    import phase1
    try:
        fenced='```python\n'+winner['code']+'\n```'
        score=phase1.transport.metric(phase1.runtime,phase1.bridge,fenced,base64.b64encode(step.read_bytes()).decode())
    except phase1.bridge.OCCTInfrastructureError as exc:
        if 'truth_import ValueError: no_valid_solid' not in str(exc): raise
        score={'valid_single':False,NORM:0.,'status':'unscorable_truth'}
    save_json(dest,{'code_sha256':key,'step_sha256':case['step_sha256'],'score':score})
    return score


def verify_code_origin(winner, original, preamble, chunk, sid):
    """Only the recorded finish omission and accepted C dimensions may edit a response."""
    from itertools import combinations
    from evo_geometry import dimensions, omit_failing_finish, prescribe
    code=original.strip()
    if code and preamble and '# helpers' not in code:
        code=preamble+'\n\n'+code
    edits=list(winner.get('operations',[]))
    if edits and 'omitted_failed_finish' in edits[0]:
        worker=file_sha(HERE/'geometry_sandbox/cad_worker_a6000.py')
        cached=read(LZH/'cache/cad_evoopt_v1/forward'/worker/sha(code)/'report.json')
        repaired=omit_failing_finish(code,cached['cad_lines'])
        finish=edits.pop(0)['omitted_failed_finish']
        check(not cached['valid_single'] and repaired and repaired[1]==finish,
              'Unverified finish removal')
        code=repaired[0]
    if not edits:
        check(code==winner['code'],'Response and winner code disagree')
        return
    before=read(chunk/'B'/sid/'winning.json')['winner']
    after=read(chunk/'C'/sid/'winning.json')
    steps=[t for t in after['parameter_trials'] if t['accepted']]
    check(before['code']==code and before['source_response']==winner['source_response']
          and after['winner']['source_response']==winner['source_response']
          and steps and steps[-1]['code_sha256']==sha(winner['code']),'Unverified C source or trial')
    helper=len((preamble+'\n\n').splitlines()) if preamble and code.startswith(preamble+'\n\n') else 0
    params=dimensions(code,helper)
    for indices in combinations(range(len(params)),len(edits)):
        if all(params[i][1:]==(e['old'],e['parameter']) for i,e in zip(indices,edits)):
            if prescribe(code,{i:e['new'] for i,e in zip(indices,edits)},helper)==winner['code']:
                return
    raise RuntimeError('C dimension edits do not reproduce winner')


def native(case, winner, initial, chunk):
    # Keep the winner's own native response; stage C can change the executable code.
    src=Path(winner['source_response']).resolve()
    first=Path(initial['source_response']).resolve()
    private=(chunk/'private_receipts'/case['id']).resolve()
    check(src.parent==first.parent==private and first.name=='a0.json','Unexpected response path')
    resp,prompt=read(src),read(first)
    check(resp['model']==prompt['model']==ALIAS and resp['id']==prompt['id']==case['id'],'Reply identity mismatch')
    if resp['finish_reason']!='stop' or winner['truncated'] or not resp.get('reasoning_content','').strip():
        return None
    messages=prompt['prompt_messages']
    check([m['role'] for m in messages]==['system','user'],'Invalid B0 prompt')
    user=messages[1]['content']
    check([part['path'] for part in user if part['type']=='image']==case['images'],'Changed B0 image order')
    from evo_search import ORIGIN, settings
    check([p['text'] for p in user if p['type']=='text']==[ORIGIN],'Unexpected B0 question')
    content=resp['content']
    _,preamble,extract,_=settings(ALIAS)
    original=extract(content)
    verify_code_origin(winner,original,preamble,chunk,case['id'])
    if any(t in s for t in ('<think>','</think>','<|im_end|>','<|im_start|>')
           for s in (content,resp['reasoning_content'])):
        return None
    matches=list(FENCE.finditer(content))
    if len(matches)==1:
        m=matches[0]
        body=content[:m.start(2)]+winner['code']+content[m.end(2):]
    elif not matches:
        body='```python\n'+winner['code']+'\n```'
    else:
        return None
    check(extract(body).strip()==winner['code'].strip(),'Training answer differs from scored code')
    messages=[messages[0],{'role':'user','content':[{'type':'image'} if p['type']=='image' else p for p in user]},
              {'role':'assistant','content':body,'reasoning_content':resp['reasoning_content']}]
    return {'id':case['id'],'images':case['images'],'messages':messages,'source_response':str(src),
            'source_sha256':file_sha(src),'source_reasoning_sha256':sha(resp['reasoning_content']),
            'code_sha256':sha(winner['code']),'source_finish_reason':'stop'}


def select_batch(ids, source, stages, chunk, priority, proc, counts, *, need_anchors=True, cached_anchors_only=False):
    # Training only. All four searches finish and seal before any reference is scored.
    selected={}
    scores={i:{} for i in ids}
    seen={i:set() for i in ids}
    support={i:set() for i in ids}
    check_extra={}

    def score(sid, fallback):
        candidates=((f'a{k}',read(chunk/'A'/sid/f'a{k}.json')) for k in range(6)) if fallback else (
            (st,stages[st][sid]) for st in ('C','B','A','B0'))
        ranked=[]
        for stage,winner in candidates:
            if not winner['valid_single'] or winner['truncated'] or winner['finish_reason']!='stop':
                continue
            key=sha(winner['code'].strip())
            pair=(winner['source_response'],key)
            if pair in seen[sid]: continue
            if fallback and sid in check_extra:
                src,chosen_key=check_extra[sid]
                if pair[0]==src or key==chosen_key: continue
            seen[sid].add(pair)
            if key not in scores[sid]:
                scores[sid][key]=geometry(source[sid],winner)
            s=scores[sid][key]
            minimum=.80 if cached_anchors_only or (fallback and sid in check_extra) else .70
            if s.get('valid_single') and s.get(NORM,0.)>=minimum:
                ranked.append((s[NORM],stage,winner,pair))
        return sorted(ranked,key=lambda x:-x[0])

    with ThreadPoolExecutor(max_workers=20) as pool:
        for fallback in ((True,) if cached_anchors_only else (False,True)):
            pending=[i for i in ids if i not in selected or i in check_extra]
            if not pending: break
            if cached_anchors_only:
                counts['anchor_upgrade_checks']+=len(pending)
            elif fallback:
                counts['fallback_cases']+=len(pending)-len(check_extra)
                counts['anchor_support_checks']+=len(check_extra)
            for sid,ranked in zip(pending,pool.map(score,pending,[fallback]*len(pending)),strict=True):
                usable=[]
                for value,stage,winner,pair in ranked:
                    item=native(source[sid],winner,stages['B0'][sid],chunk)
                    if item is None:
                        counts['missing_native_or_ambiguous']+=1
                        continue
                    if fallback and sid in check_extra:
                        # A second independent answer corroborates the winner, never replaces it.
                        chosen,stat,_=selected[sid]
                        selected[sid]=(chosen,stat,True)
                        counts['anchors_from_cached_support']+=1
                        break
                    stat=None
                    if cached_anchors_only:
                        # Both the replacement and its witness must be usable native responses.
                        batch,stat=encode(item,proc)
                        if batch is None:
                            counts['over_length']+=1
                            continue
                    if value>=.8: support[sid].add(pair)
                    usable.append((value,stage,item,pair,stat))
                for value,stage,item,(src,key),stat in usable:
                    independent=any(s!=src and k!=key for s,k in support[sid])
                    anchor=value>=.8 and (priority[sid]>=.8 or independent)
                    if cached_anchors_only and not anchor: continue
                    if stat is None:
                        batch,stat=encode(item,proc)
                        if batch is None:
                            counts['over_length']+=1
                            continue
                    item.update(training_score=value,source_stage=stage)
                    selected[sid]=(item,stat,anchor)
                    if not fallback and need_anchors and value>=.8 and not anchor:
                        check_extra[sid]=(src,key)
                    if fallback and not cached_anchors_only: counts['fallback_recovered']+=1
                    break
    return selected


def assemble():
    from itertools import zip_longest
    source=training_pool()
    priority={sid:prior_score(r) for sid,r in source.items()}
    pinned=sorted((sid for sid in source if priority[sid]>=.8),key=lambda i:(-priority[i],i))
    rest=sorted(set(source)-set(pinned),key=lambda i:sha('evo-42 '+i))
    # Interleave easy familiar objects and weak subjects. The second list retains source diversity.
    ordered=[i for block in zip_longest(pinned, *[iter(rest)]*5) for i in block if i is not None]
    check(len(set(ordered))==len(ordered)==850,'Wrong selection order')
    proc=processor()
    cores=[]; anchors=[]; stats={}; counts=Counter(); deferred=[]
    sys.path.append(str(LZH/'sim_sft_v1'))
    for start in range(0,len(ordered),48):
        ids=ordered[start:start+48]
        chunk=LABEL/f'batch-{start:03}'; manifest=chunk/'inputs.jsonl'
        lines(manifest,({'id':i,'images':source[i]['images']} for i in ids))
        stages={st:search(chunk,st,manifest) for st in ('B0','A','B','C')}
        selected=select_batch(ids,source,stages,chunk,priority,proc,counts,need_anchors=len(anchors)<70)
        low={}
        for sid in ids:
            if sid not in selected: continue
            item,stat,anchor=selected[sid]
            if item['training_score']<.80 and item['source_stage'] in stages:
                low[sid]=stages['B0'][sid]
            if anchor and len(anchors)<80:
                item['type']='anchor'; anchors.append(item)
            elif len(cores)<400:
                item['type']='core'; cores.append(item)
            stats[sid]=stat
        if low: deferred.append((chunk,low))
        if len(cores)<320 and len(cores)+len(anchors)>=390:
            n=320-len(cores)
            for item in anchors[-n:]: item['type']='core'
            cores.extend(anchors[-n:])
            del anchors[-n:]
            counts['surplus_anchors_to_core']+=n
        save_json(LABEL/'progress.json',{'cases':start+len(ids),'source_cases':len(source),
                  'core':len(cores),'anchors':len(anchors),'screen':dict(counts)})
        if len(cores)>=320 and len(anchors)>=70: break
    if len(anchors)<70 and len(cores)+len(anchors)>=390:
        # Only revisit cached A responses if all primary batches still lack anchors.
        for chunk,low in deferred:
            upgrades=select_batch(list(low),source,{'B0':low},chunk,priority,proc,counts,cached_anchors_only=True)
            for sid,(item,stat,_) in upgrades.items():
                item['type']='anchor'
                anchors.append(item)
                stats[sid]=stat
                counts['anchors_promoted_from_cache']+=1
                if len(anchors)==70: break
            if len(anchors)==70: break
        anchored={item['id'] for item in anchors}
        cores=[item for item in cores if item['id'] not in anchored]
        save_json(LABEL/'progress.json',{'cases':len(ordered),'source_cases':len(source),
                  'core':len(cores),'anchors':len(anchors),'screen':dict(counts)})
    check(len(cores)>=320 and len(anchors)>=70,'Insufficient verified native responses; see native_labels/progress.json')
    if counts['surplus_anchors_to_core'] or counts['anchors_promoted_from_cache']:
        order={sid:i for i,sid in enumerate(ordered)}
        for group in (cores,anchors): group.sort(key=lambda item:order[item['id']])
    chosen=cores+anchors
    lines(TRAIN_FILE,chosen)
    save_json(RUN/'prepared_train.json',{'usable':[{'id':r['id'],'index':i,**stats[r['id']]} for i,r in enumerate(chosen)],
        'excluded':[],'dataset_sha256':file_sha(TRAIN_FILE),'format_sha256':file_sha(HERE/'native_contract.py'),
        'native_reply_source_verified':True,'test_overlap':0,'dev_overlap':0,'val_overlap':0,'max_seq_len':8192,
        'core':len(cores),'anchors':len(anchors),'screen':dict(counts),'supervision':'native assistant suffix through end of turn'})


def train(mode):
    idle=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
    check(not idle,'Training requires four free cards')
    call(ENV/'torchrun','--standalone','--nproc_per_node=4','--max_restarts=0',HERE/'train_adapter.py',mode)


def main():
    os.umask(0o077)
    RUN.mkdir(parents=True,exist_ok=True)
    check(read(WEIGHTS)['gate_passed'],'Stage 0 gate failed')
    if not (RUN/'prepared_train.json').exists():
        service('base')
        assemble()
    rec=read(RUN/'prepared_train.json')
    check(rec['format_sha256']==file_sha(HERE/'native_contract.py') and rec['dataset_sha256']==file_sha(TRAIN_FILE)
          and len(rec['usable'])==rec['core']+rec['anchors'] and rec['core']>=320 and rec['anchors']>=70,
          'Native training manifest invalid')
    if not (RUN/'training_complete.json').exists():
        if not (RUN/'smoke_vllm_load.json').exists():
            service('stop')
            train('smoke')
            smoke=read(RUN/'smoke_training.json')
            path=RUN/'smoke_adapter'
            check(smoke['global_step']==5 and max(smoke['peak_gib_per_gpu'])<42 and
                  smoke['adapter_sha256']==file_sha(path/'adapter_model.safetensors'),'Five-step smoke gate failed')
            service('smoke',path)
            # service.py performs a real multimodal request to the mount before returning.
            proof=read(ROOT/'service_smoke.json')
            check(proof['status']=='passed' and proof['adapter_sha256']==smoke['adapter_sha256'],
                  'Missing matching vLLM request receipt')
            save_json(RUN/'smoke_vllm_load.json',proof)
        service('stop')
        train('resume')
    done=read(RUN/'training_complete.json')
    path=ROOT/'adapter_evo_v2'
    check(done['global_step']==done['total_steps'] and done['status']=='passed' and
          done['adapter_sha256']==file_sha(path/'adapter_model.safetensors') and
          done['dataset_sha256']==file_sha(TRAIN_FILE) and done['lr']==8e-6,
          'Final adapter or schedule is incomplete')
    service('adapter',path)
    proof=read(ROOT/'service_adapter.json')
    check(proof['status']=='passed' and proof['adapter_sha256']==done['adapter_sha256'],
          'Final adapter load receipt mismatch')


if __name__=='__main__':
    main()

"""Aggregate-only, paired 60-case validation of frozen base, random SFT and SIM SFT."""
import fcntl
import json
import os
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import phase1 as p1
from sim_service import check_process
from split_assets import publish,sha_file

RUN=p1.RUN
GROUPS={'G0':'qwen4-35b','G1':'adapter_rand','G2':'adapter_sim'}
STAGES={'B0':'b0','gen_014':'final'}
NORM='iou_paper_normalized'
read=lambda f:json.loads(f.read_bytes())

def row_metrics(row,alias):
    rec=p1.run_case(row,'gen_014',alias,trace_dir=None,score_stages=('b0','final'))
    if rec['id']!=row['id'] or rec['model']!=alias or rec['gen']!='gen_014':
        raise RuntimeError('Mismatched validation routing')
    if rec['reference_status']!='usable':
        raise RuntimeError('Official validation reference is unscorable; aggregate withheld')
    out={}
    for stage,key in STAGES.items():
        r=rec['stages'][key]; score=r['score']
        out[stage]={metric:score[metric] for metric in ('valid_any','valid_single',*p1.p.IOU)}
        out[stage].update({k:r[k] for k in ('prompt_tokens','generated_tokens','truncated')})
        out[stage]['scoring_timeout']=score.get('status')=='scoring_timeout'
    return out

def summarize(rows):
    mean=statistics.mean
    m={k:mean(r[k] for r in rows) for k in ('valid_any','valid_single',*p1.p.IOU)}
    score=p1.gate_evaluator.compute_gate_score({'valid_any_rate':m['valid_any'],'valid_single_rate':m['valid_single'],
             **{k:{'all_mean':m[k]} for k in p1.p.IOU}},rows)
    return {**m,'n':len(rows),'valid_single_count':sum(r['valid_single'] for r in rows),
            'avg_prompt_tokens':mean(r['prompt_tokens'] for r in rows),
            'avg_generated_tokens':mean(r['generated_tokens'] for r in rows),
            'avg_total_tokens':mean(r['prompt_tokens']+r['generated_tokens'] for r in rows),
            'truncation_count':sum(r['truncated'] for r in rows),'truncation_rate':mean(r['truncated'] for r in rows),
            'scoring_timeout_count':sum(r['scoring_timeout'] for r in rows),'gate_score':score['gate_score']}

def guard(base,tuned):
    # Canonical SIM regret analyzer counts significant positive/negative movements (>0.05).
    # The current plan defines mastered as valid single and >=0.78 in G0.
    pairs=list(zip(base,tuned,strict=True))
    delta=[b[NORM]-a[NORM] for a,b in pairs]
    mastered=[i for i,(a,_) in enumerate(pairs) if a['valid_single'] and a[NORM]>=.78]
    gain=sum(d for d in delta if d>.05+1e-12); hurt=sum(-d for d in delta if d<-.05-1e-12)
    severe=sum(delta[i]<-.08-1e-12 for i in mastered)
    valid=sum(r['valid_single'] for r in tuned)/len(tuned)
    return {'n':len(pairs),'mastered_eval_count':len(mastered),'severe_mastered_breaks':severe,
            'total_gain':gain,'total_hurt':hurt,'gain_hurt_ratio':gain/hurt if hurt else None,
            'gain_hurt_ratio_defined':bool(hurt),'gain_count':sum(d>.05+1e-12 for d in delta),
            'hurt_count':sum(d<-.05-1e-12 for d in delta),
            'all_delta_gain':sum(max(d,0) for d in delta),'all_delta_hurt':sum(max(-d,0) for d in delta),
            'ratio_pass':hurt==0 or gain+1e-12>=1.2*hurt,'valid_single_pass':valid>=.96,'anchor_pass':severe<=2,
            'passed':valid>=.96 and severe<=2 and (hurt==0 or gain+1e-12>=1.2*hurt)}

def compare(results,n):
    if set(results)!=set(GROUPS) or any(len(x)!=n for x in results.values()): raise ValueError('Unequal paired denominators')
    groups={}; regret={}; deltas={}
    for g,rows in results.items():
        groups[g]={s:summarize([r[s] for r in rows]) for s in STAGES}
        if g=='G0': continue
        regret[g]={s:guard([r[s] for r in results['G0']],[r[s] for r in rows]) for s in STAGES}
    for g1,g0 in [('G1','G0'),('G2','G0'),('G2','G1')]:
        deltas[g1+'-'+g0]={s:{k:groups[g1][s][k]-groups[g0][s][k] for k in
            (NORM,'iou_scale_aligned','iou_raw','valid_single','avg_total_tokens','truncation_rate','gate_score')} for s in STAGES}
    return {'groups':groups,'paired_deltas':deltas,'GUARD_soft_hurt':regret,
            'preregistered_checks':{'G2_B0_norm_above_both':all(groups['G2']['B0'][NORM]>groups[g]['B0'][NORM] for g in ('G0','G1')),
                'G2_gen014_norm_gain_ge_0.008':deltas['G2-G0']['gen_014'][NORM]>=.008,
                'G2_gen014_gate_gain_ge_0.008':deltas['G2-G0']['gen_014']['gate_score']>=.008}}

def service_evidence():
    service=read(RUN/'service.json')
    if not check_process(service) or service['topology']!='A_mtp': raise RuntimeError('Required launch identity is not live')
    args=service['args']
    aliases={f'{alias}={RUN/alias}' for alias in ('adapter_rand','adapter_sim')}
    if '--enable-lora' not in args or args[args.index('--max-lora-rank')+1]!='16' or not aliases<=set(args):
        raise RuntimeError('Unexpected mounted adapters')
    with urlopen('http://127.0.0.1:18080/v1/models',timeout=10) as response: names={v['id'] for v in json.load(response)['data']}
    if not set(GROUPS.values())<=names: raise RuntimeError('Model routing unavailable')
    receipts=read(RUN/'final_load.json')
    audits={}
    for arm in ('rand','sim'):
        alias='adapter_'+arm
        rec=read(RUN/'training'/arm/'training_complete.json')
        sig=sha_file(RUN/alias/'adapter_model.safetensors')
        cfg=read(RUN/alias/'adapter_config.json')
        load=receipts[alias]
        if (rec['status']!='passed' or rec['global_step']!=rec['total_steps'] or rec['epochs']!=2 or
                cfg['r']!=16 or cfg['lora_alpha']!=32 or rec['adapter_sha256']!=sig or rec['world_size']!=4 or
                load['status']!='passed' or load['service_pid']!=service['pid'] or load['adapter_sha256']!=sig or
                load['request']['served_model']!=alias or rec['dataset_sha256']!=sha_file(RUN/f'sft_{arm}.jsonl')):
            raise RuntimeError('Training / bound-model provenance mismatch: '+alias)
        audits[alias]={'weights_sha256':sig,'config_sha256':sha_file(RUN/alias/'adapter_config.json'),'training_rows_sha256':rec['dataset_sha256'],'global_step':rec['global_step']}
    return {'pid':service['pid'],'start_ticks':service['start_ticks'],'adapters':audits}

def run():
    p1.integrity()
    state=service_evidence()
    audit=read(RUN/'split_audit.json')
    if audit['status']!='passed' or any(audit['intersections'].values()) or audit['val_step_byte_identical']!=60:
        raise RuntimeError('Validation split gate failed')
    path=Path(audit['val_manifest_path'])
    if sha_file(path)!=audit['val_manifest_sha256']: raise RuntimeError('Validation routing changed')
    rows=[json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    frozen=p1.RSI/'readonly_eval/splits'
    target=[json.loads(x)['id'] for x in (frozen/'val_gate.jsonl').read_text().splitlines()]
    if len(rows)!=len(set(target)) or len(rows)!=60 or [r['id'] for r in rows]!=target: raise RuntimeError('Mismatched paired rows')
    for r in rows:
        if len(set(r['images']))!=8 or len(r['images'])!=8 or Path(r['step_path']).resolve()!=(frozen/'val_steps'/(r['id']+'.step')).resolve():
            raise RuntimeError('Validation source mismatch')
    settings={'group_aliases':GROUPS,'manifest_sha256':audit['val_manifest_sha256'],'adapter_receipts':state['adapters'],
            'harness_sha256':sha_file(p1.RSI/'archive/gen_014/cad_harness.py'),'runner_sha256':sha_file(p1.__file__),
            'worker_sha256':sha_file(p1.LEGACY/'cad_worker_a6000.py'),'comparison_code_sha256':sha_file(__file__),
            'temperature':0.0,'max_tokens':12288,'reasoning_effort':'low','max_requests':24,'max_cad_workers':20,
            'B0_definition':'first assistant response of the very same gen_014 trajectory',
            'GUARD_definition':'Evaluation-only mastered subset is pinned from G0 before either tuned comparison: valid_single and Norm>=0.78 within that mode. Severe loss: delta < -0.08. Legacy significant gain/hurt: abs(delta)>0.05 across all 60. Zero hurt passes ratio gate. Training replay anchors are disjoint from validation.'}
    dest=RUN/'val_gate_ablation.json'
    if dest.exists():
        done=read(dest)
        if done['status']=='completed' and done['settings']==settings and done['n']==60: return
        raise RuntimeError('Existing validation report differs')
    results={}
    # Interleave the arms by case within one shared 24-request pool. Only aggregates leave memory.
    tasks=[(r,g) for r in rows for g in GROUPS]
    def calc(pair):
        r,g=pair
        return g,row_metrics(r,GROUPS[g])
    with ThreadPoolExecutor(max_workers=24) as pool:
        for g,metrics in pool.map(calc,tasks): results.setdefault(g,[]).append(metrics)
    report=compare(results,60)
    if service_evidence()!=state: raise RuntimeError('Live endpoint identity changed during validation')
    p1.integrity()
    publish(dest,json.dumps({'status':'completed','n':60,'settings':settings,**report},allow_nan=False,indent=2).encode()+b'\n')

if __name__=='__main__':
    os.umask(0o077)
    with (RUN/'phase4.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()


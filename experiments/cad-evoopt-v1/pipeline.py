"""Resume sealed steps in order. Run geometry separately and never feed evaluation labels to search."""
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from bench_manifest import MAN, RUN, SIM, digest, lines, prepare, publish, read

SRC=Path(__file__).resolve().parent
JUDGE=RUN/'stage0_judge_release.json'
STATE=RUN/'pipeline_state.json'
ACTIVE=''

def state(stage, status='running', **more):
    global ACTIVE
    ACTIVE=stage
    publish(STATE,dict(stage=stage,status=status,pid=os.getpid(),at=time.time(),**more))

def call(name, *args):
    subprocess.run([sys.executable,'-u',str(SRC/name),*map(str,args)],cwd=SRC,check=True,stdin=subprocess.DEVNULL)

def calibration():
    state('stage0_v2')
    lock=RUN/'stage0_v2_lock.json'
    report=RUN/'stage0_v2_confirmation.json'
    if not report.exists():
        call('stage0_v2.py')
    policy=read(lock)
    r=read(report)
    if (r['status']!='completed' or r['lock_sha256']!=digest(lock) or r['policy']!=policy
            or (r['n'],r['comparable'],r['candidate_count'])!=(596,569,2070)
            or policy['n_calibration']!=260 or policy['judge_sha256']!=digest(SRC/'judge_v2.py')
            or policy['feature_sha256']!=digest(SRC/'vista_judge.py')
            or policy['implementation_sha256']!=digest(SRC/'stage0_v2.py')):
        raise ValueError('Stage 0 v2 provenance mismatch')
    if not r['gate_passed'] or r['outside_band_winners']:
        state('stage0_v2','gate_not_passed')
        return False
    publish(JUDGE,dict(**policy,gate_passed=True,confirmation_sha256=digest(report)))
    return True

def ensure_service(mode):
    state('vllm_'+mode)
    call('service.py',mode)

def arm_stage(arm,st):
    state(f'{arm}_{st}')
    path=RUN/'bench'/arm
    model='qwen4-35b' if arm=='base' else 'adapter_evo_v2'
    call('evo_search.py','--stage',st,'--manifest',MAN/'bench.jsonl','--run',path,'--model',model,'--weights',JUDGE)
    state(f'{arm}_{st}_geometry')
    call('score_stage.py',arm,st)
    report=read(path/'metrics'/(st+'.json'))
    if arm=='base':
        publish(RUN/('base_B0_metrics.json' if st=='B0' else 'stage'+st+'_metrics.json'),report)
    return report

def paired(left,right,stage):
    a={x['id']:x for x in read(left/'metrics'/(stage[0]+'_cases.json'))}
    b={x['id']:x for x in read(right/'metrics'/(stage[1]+'_cases.json'))}
    if a.keys()!=b.keys() or len(a)!=120:
        raise ValueError('Incompatible paired evaluation')
    out={}
    for split in ('dev','val'):
        keys=sorted(i for i in a if a[i]['split']==b[i]['split']==split)
        if len(keys)!=60:
            raise ValueError('Paired cohort changed')
        result={}
        for metric in ('iou_paper_normalized','iou_scale_aligned','iou_raw','valid_single'):
            arr=np.array([float(b[i][metric])-float(a[i][metric]) for i in keys])
            sample=np.random.default_rng(42).choice(arr,(5000,60),replace=True).mean(1)
            result[metric]={'mean_delta':float(arr.mean()),'case_bootstrap_95ci':np.quantile(sample,[.025,.975]).tolist(),
                            'gain':int(sum(arr>1e-6)),'hurt':int(sum(arr< -1e-6))}
        norm='iou_paper_normalized'
        mastered=[i for i in keys if a[i]['valid_single'] and a[i][norm]>=.78]
        result['GUARD']={'pinned_mastered':len(mastered),'soft_hurt_ids':[i for i in mastered if b[i][norm]-a[i][norm]<-.08],
                         'gain_gt_0p05':sum(b[i][norm]-a[i][norm]>.05 for i in keys),
                         'hurt_gt_0p05':sum(a[i][norm]-b[i][norm]>.05 for i in keys)}
        out[split]=result
    return out

def original_gen014():
    from phase4 import summarize
    dev=[]
    for row in lines(MAN/'image_dev.jsonl'):
        rec=read(SIM/'phase1'/row['id']/'gen_014/scored.json')
        final=rec['stages']['final']
        if rec['reference_status']!='usable' or rec['id']!=row['id']:
            raise ValueError('Previous development reference invalid')
        v=final['score']
        dev.append({**v,**{k:final[k] for k in ('prompt_tokens','generated_tokens','truncated')},
                    'scoring_timeout':v.get('status')=='scoring_timeout'})
    old=read(SIM/'val_gate_ablation.json')
    if old['status']!='completed' or old['n']!=60:
        raise ValueError('Original validation baseline incomplete')
    return {'dev':summarize(dev),'val':old['groups']['G0']['gen_014']}

def run():
    state('manifest_check')
    prepare()
    sys.path.append('/data/lzh/sim_sft_v1')
    from phase1 import integrity
    integrity()
    if not calibration():
        return
    if not (RUN/'installation.json').exists():
        state('waiting_for_verified_deployment')
        for _ in range(180):
            if (RUN/'installation.json').exists():
                break
            time.sleep(5)
    files=read(RUN/'installation.json')['sha256']
    for name,sha in files.items():
        if digest(SRC/name)!=sha:
            raise RuntimeError('Installed code drift: '+name)
    base=RUN/'bench/base'
    adapter=RUN/'bench/adapter'
    ensure_service('base')
    stages={}
    for s in ('A','B0','B','C'):
        stages['base_'+s]=arm_stage('base',s)
    state('stageD_distillation')
    call('stage_d.py')
    for s in ('B0','A','B','C'):
        stages['adapter_'+s]=arm_stage('adapter',s)
    integrity()
    deltas={'base_'+a+'_to_'+b:paired(base,base,(a,b)) for a,b in [('B0','A'),('A','B'),('B','C')]}
    deltas.update({'adapter_minus_base_'+s:paired(base,adapter,(s,s)) for s in ('B0','C')})
    publish(RUN/'stageD_metrics.json',{'status':'completed','stages':{s:stages['adapter_'+s] for s in ('B0','A','B','C')},
            'paired_to_base':{k:v for k,v in deltas.items() if k.startswith('adapter_minus')}})
    old=read(SIM/'val_gate_ablation.json')
    ladder={'G0':original_gen014(),**{name:stages[key]['groups'] for name,key in
            [('S_A','base_A'),('S_AB','base_B'),('S_ABC','base_C'),('S_ABCD','adapter_C')]}}
    report={'status':'completed','ladder':ladder,'stages':stages,'deltas':deltas,'judge_sha256':digest(JUDGE),'manifest_sha256':digest(MAN/'bench.jsonl'),
            'historical_val_reference_12288_tokens':old['groups']['G0'],'current_max_tokens_per_call':8192,
            'paired_uncertainty':'5000 resamples over case IDs; percentile 95% intervals, identical index sets for all metrics',
            'evaluation_sets':['dev_evolve60','val_gate60'],'test500_accessed':False}
    publish(RUN/'ablation_ladder_report.json',report)
    ensure_service('stop')
    state('completed','completed',report=str(RUN/'ablation_ladder_report.json'))

if __name__=='__main__':
    os.umask(0o077)
    with (RUN/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if STATE.exists() and read(STATE).get('status')=='completed':
            sys.exit(0)
        try:
            run()
        except Exception as exc:
            state(ACTIVE,'attention_required',error_type=type(exc).__name__,exit_code=getattr(exc,'returncode',None))
            raise

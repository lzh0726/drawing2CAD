"""Evaluate independent geometry only after the entire blind population is sealed."""
import argparse
import base64
import hashlib
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from bench_manifest import RUN, MAN, SIM, digest, lines, read, publish
sys.path.append('/data/lzh/sim_sft_v1')
import phase1 as p1
import phase4 as p4

def assess(run, stage):
    sealed_path = run/stage/'sealed.json'
    sealed = read(sealed_path)
    refs = {r['id']:r for r in lines(MAN/'bench_refs.jsonl')}
    rows = sealed['rows']
    if (sealed['stage']!=stage or len(rows)!=120 or {r['id'] for r in rows}!=set(refs)
            or digest(MAN/'bench_refs.jsonl')!=read(RUN/'manifest_audit.json')['reference_manifest']):
        raise ValueError('Prediction seal or reference population invalid')
    cache = RUN/'scoring_cache'
    cache.mkdir(exist_ok=True)
    scorer = digest(p1.LEGACY/'cad_worker_a6000.py') + digest(p1.LEGACY/'cad_worker_bridge.py') + digest(p1.LEGACY/'p0_vllm_holdout.py')
    def score(r):
        ref=refs[r['id']]
        from pathlib import Path
        blob=Path(ref['step_path']).read_bytes()
        if hashlib.sha256(blob).hexdigest()!=ref['step_sha256']:
            raise ValueError('Reference changed')
        code=r['code'] or ''
        key=hashlib.sha256((ref['step_sha256']+scorer+code).encode()).hexdigest()
        path=cache/(key+'.json')
        if path.exists():
            metric=read(path)
        else:
            metric=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',base64.b64encode(blob).decode())
            if metric.get('status')!='scoring_timeout':
                publish(path,metric)
        return {**metric,'id':r['id'],'split':ref['split'],'code_sha256':hashlib.sha256(code.encode()).hexdigest(),
                'prompt_tokens':r['total_prompt_tokens'],'generated_tokens':r['total_completion_tokens'],
                'truncated':r['any_truncated'],'winner_truncated':bool(r['truncated']),
                'scoring_timeout':metric.get('status')=='scoring_timeout'}
    with ThreadPoolExecutor(max_workers=20) as pool:
        metrics=list(pool.map(score,rows))
    groups={}
    for split in ('dev','val'):
        group=[r for r in metrics if r['split']==split]
        groups[split]={**p4.summarize(group),'winner_truncation_rate':statistics.mean(r['winner_truncated'] for r in group)}
    report={'model':sealed['model'],'stage':stage,'status':'completed','groups':groups,
            'geometry_on_all_60':True,'truncation_rate_definition':'any generation truncated in entire search tree',
            'scoring_timeouts_count_as_zero':True,'sealed_sha256':digest(sealed_path),'scoring_implementation':scorer}
    out=run/'metrics'
    publish(out/(stage+'_cases.json'),metrics)
    publish(out/(stage+'.json'),report)
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=['base','adapter'])
    parser.add_argument('stage',choices=['B0','A','B','C'])
    a=parser.parse_args()
    assess(RUN/'bench'/a.arm,a.stage)

from bench_manifest import RUN, SIM, MAN, read, lines, digest, publish
from pathlib import Path
import hashlib, statistics
import numpy as np
split={e['id']:e['split'] for e in lines(MAN/'bench_refs.jsonl')}
assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
assert len(split)==120 and sum(g=='dev' for g in split.values())==60
legacy=Path('/data/lzh/vllm_rft')
scorer=''.join(digest(legacy/p) for p in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
norm='iou_paper_normalized'
fields=(norm,'iou_raw','iou_scale_aligned','iou_translation_aligned','valid_any','valid_single')
results={}
seen={}
mismatches=[]
for arm in ('base','adapter'):
 path=RUN/'bench'/arm
 for stage in ('A','B0','B','C'):
  stat=path/'metrics'/(stage+'.json')
  if not stat.is_file():continue
  f=path/stage/'sealed.json'
  report=read(stat)
  assert report['status']=='completed' and report['sealed_sha256']==digest(f) and report['scoring_implementation']==scorer
  sr=read(f)['rows']
  mr=read(path/'metrics'/(stage+'_cases.json'))
  sel={r['id']:r for r in sr}
  arr={r['id']:r for r in mr}
  assert len(sr)==len(mr)==120 and sel.keys()==arr.keys()==split.keys()
  for sid,v in arr.items():
   win=sel[sid]
   assert split[sid]==v['split'] and hashlib.sha256((win['code'] or '').encode()).hexdigest()==v['code_sha256']
   assert win['total_completion_tokens']==v['generated_tokens'] and win['any_truncated']==v['truncated'] and win['truncated']==v['winner_truncated']
   assert all(0<=v[k]<=1+1e-6 for k in fields)
   if v['scoring_timeout']: assert v[norm]==0.
   key=(sid,v['code_sha256'])
   if key in seen and (max(abs(float(v[k])-float(seen[key][k])) for k in fields)>1e-6 or seen[key]['scoring_timeout']!=v['scoring_timeout']):
    mismatches.append((arm,stage,split[sid]))
   seen[key]=v
  results[arm,stage]=arr
  for g in ('dev','val'):
   q=[v for v in mr if v['split']==g]
   m=report['groups'][g]
   assert len(q)==60 and m['n']==60
   assert all(abs(statistics.mean(v[k] for v in q)-m[k])<1e-10 for k in fields)
   assert m['valid_single_count']==sum(v['valid_single'] for v in q)
   assert abs(m['winner_truncation_rate']-statistics.mean(v['winner_truncated'] for v in q))<1e-10
   assert m['scoring_timeout_count']==sum(v['scoring_timeout'] for v in q)
   print(arm,stage,g,'n',len(q),*[round(m[k],5) for k in [norm,'iou_scale_aligned','iou_raw','gate_score']],m['valid_single_count'],'any/winner/timeout',m['truncation_count'],sum(v['winner_truncated'] for v in q),m['scoring_timeout_count'],'tokens',round(m['avg_generated_tokens'],1))
  if arm=='base' and stage=='A':
   audit=RUN/'diagnostics/dev_k6/report_60.json'
   ds=read(audit)['cases']
   print('dev_matches_v2',sum(abs(arr[r['id']][norm]-r['metrics']['v2'])<1e-6 for r in ds))
print('completed reports',len(results),'anomalies_same_code',len(mismatches))
for arm in ('base','adapter'):
 for a,b in [('B0','A'),('A','B'),('B','C')]:
  if not ((arm,a) in results and (arm,b) in results):continue
  for g in ('dev','val'):
   keys=sorted(i for i,j in split.items() if j==g)
   d=np.array([results[arm,b][i][norm]-results[arm,a][i][norm] for i in keys])
   ci=np.quantile(np.random.default_rng(42).choice(d,(10000,60)).mean(1),[.025,.975])
   print(arm,a,b,g,round(d.mean(),5),ci.round(5).tolist(),int(sum(d>1e-6)),int(sum(d< -1e-6)))

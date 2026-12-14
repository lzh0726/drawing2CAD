"""Validate the provenance and timeout status of all original dev choices before K8 comparison."""
from bench_manifest import RUN, MAN, read, lines, digest
from iter2_bank import OUT as B,I,BASE,FIELDS
from iter2_joint import sha,pin
from score_stage import p1
from collections import Counter
A=B/'dev'
refs={q['id']:q for q in lines(MAN/'bench_refs.jsonl') if q['split']=='dev'}
assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
scorer=''.join(digest(p1.LEGACY/q) for q in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
assert scorer==read(BASE/'metrics/C.json')['scoring_implementation']
base={v['id']:v for v in read(BASE/'metrics/C_cases.json') if v['split']=='dev'}
old={r['id']:r for r in read(I/'transfer/sealed.json')}
cache={}
for r in read(I/'joint_after_B/dev/metrics.json'):
 sid=r['id']
 cache[sid,r['code_sha256']]=('joint',r)
 cache[sid,old[sid]['metrics']['nearest']['sha']]=('transfer',read(I/'transfer/scores'/(sid+'.json')))
known={q['id']:q['sha'] for q in read(A/'sealed.json')}
counts=Counter()
timeouts=Counter()
checked={}
for r in read(A/'paired.json'):
 sid=r['id']
 path=A/'blind'/(sid+'.json')
 assert known[sid]==digest(path)
 ans=read(path)
 assert r['metrics'].keys()=={k for k,v in ans['visual'].items() if v['ok']}
 for name,metrics in r['metrics'].items():
  code=ans['codes'][name]
  ck=sha(code)
  assert ck==ans['visual'][name]['sha']
  if (sid,ck) in cache:
   src,m=cache[sid,ck]
  elif ck==base[sid]['code_sha256']:src,m='base',base[sid]
  else:src,m='bank',read(A/'scores'/(sha(refs[sid]['step_sha256']+scorer+code)+'.json'))
  assert all(m[k]==metrics[k] for k in FIELDS) and ('timeout' in m or 'scoring_timeout' in m)
  counts[src]+=1
  if m.get('timeout',m.get('scoring_timeout')):timeouts[src]+=1
  checked[sid,name]=ck
assert len(checked)==299 and len(known)==60 and read(A/'report.json')['seal']==digest(A/'sealed.json')
stats=dict(prior_queries=len(known),prior_valid=len(checked),counts=counts,timeouts=sum(timeouts.values()),by_source=timeouts,
        paired=digest(A/'paired.json'),scorer=scorer,blind_seal=digest(A/'sealed.json'))
pin(I/'dev8_prior_audit/report.json',stats)
print(stats['counts'],stats['timeouts'])

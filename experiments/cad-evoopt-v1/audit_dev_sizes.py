from bench_manifest import RUN, SIM, MAN, read, lines, digest, publish
from pathlib import Path
import statistics, hashlib, json
from evo_search import settings
from size_slots import prescribe
d=RUN/'diagnostics'
ref=d/'route_39_precommit.json'
route=read(ref)
assert digest(ref)=='a5100ef8cc74c9cee145824ac8a39af159d2ffb713c13b31f9f7d43dc6928811'
dev={r['id']:r for r in read(RUN/'bench/base/metrics/A_cases.json') if r['split']=='dev'}
pilot=read(d/'joint_dimensions/plan.json')['ids']
ids=read(d/'joint_confirm/plan.json')['ids']
assert set(ids)==set(route['choices'])==dev.keys()-pilot.keys() and len(ids)==39 and len(pilot)==21
assert route['joint_plan']==digest(d/'joint_confirm/plan.json') and route['coordinate_plan']==digest(d/'coordinate_control/plan.json')
def sha(code):return hashlib.sha256(code.encode()).hexdigest()
prefix=settings('qwen4-35b')[1]+'\n\n'
norm='iou_paper_normalized'
keys=['valid_single',norm,'iou_scale_aligned','iou_raw']
def audit(name,stamps):
 base=d/name
 src=read(base/'report.json')
 assert src['plan_sha256']==digest(base/'plan.json')
 cases={x['id']:x for x in src['cases']}
 assert len(src['cases'])==len(stamps) and cases.keys()==stamps.keys()
 rows={}
 for sid,stamp in stamps.items():
  seal=d/'dev_k6/sealed'/(sid+'.json')
  assert sid in dev and digest(seal)==stamp
  r=cases[sid]
  win=read(RUN/'bench/base/A'/sid/'winning.json')
  old=win['winner']
  x=read(base/'selected'/(sid+'.json'))
  assert x['before_hash']==read(seal)['hashes'][read(seal)['choice']['v2']]
  assert sha(old['code'])==dev[sid]['code_sha256']
  assert len(x['trials'])==r['probes']<=32 and x['changed']==(x['code']!=old['code'])
  before=dev[sid]
  assert abs(before[norm]-r['before'])<1e-7 and before['valid_single'] and not before['scoring_timeout']
  j=old['judge_score'];sil=old['sil'];last=None
  for t in x['trials']:
   if not t['accepted']:continue
   proposed=t.get('score',t.get('judge_score'))
   assert proposed>j+.002 and t['sil']>=max(win['sil_floor'],old['sil']-.015,sil-.015)
   j,sil,last=proposed,t['sil'],t
  assert abs(j-old['judge_score']-r['delta_j'])<1e-9
  assert (last is not None)==x['changed']
  if last:
   if name=='coordinate_control':
    assert last['valid_single'] and last['code_sha256']==sha(x['code'])
   else:
    k=len(prefix.splitlines()) if old['code'].startswith(prefix) else 0
    assert x['code']==prescribe(old['code'],{int(i):v for i,v in last['changed'].items()},k)
   actual=read(base/'occt'/(sid+'.json'))
   assert actual.get('status')!='scoring_timeout'
  else:
   actual=before
  assert abs(r['after']-(actual[norm] if actual['valid_single'] else 0.))<1e-7
  rows[sid]=dict(before={k:before[k] for k in keys},after={k:actual[k] for k in keys},probes=r['probes'],delta=r['delta'],delta_j=r['delta_j'],changed=x['changed'],joint_steps=sum(t['kind']=='joint' and t['accepted'] for t in x['trials'] if 'kind' in t))
 return rows
def summary(rows):
 info=dict(n=len(rows),probes=sum(x['probes'] for x in rows),modified=sum(x['changed'] for x in rows),
  accepted_joint_steps=sum(x['joint_steps'] for x in rows),visual_gain_but_iou_loss=sum(x['delta_j']>0 and x['delta']< -1e-6 for x in rows))
 for field in ('before','after'):
  info[field]={k:statistics.mean(x[field][k] for x in rows) for k in keys}
 return info
a=audit('joint_dimensions',pilot)
b=audit('joint_confirm',ids)
c=audit('coordinate_control',ids)
assert all(b[i]['before']==c[i]['before'] for i in ids)
r={sid:(b if rule['choose']=='joint' else c)[sid] for sid,rule in route['choices'].items()}
out={k:summary(list(v.values())) for k,v in [('pilot',a),('joint39',b),('coordinate39',c),('dispatch39',r),('joint60',a|b)]}
for name,m in out.items():
 print(name,m['n'],m['probes'],m['modified'],m['visual_gain_but_iou_loss'],*[round(m['after'][k],6) for k in keys])
publish(d/'verified_dimensions.json',dict(method='Development only. Verify source code, final edit, valid single, score, constraints and 32-probe ceiling for each of two solvers. Selected from Stage A before any B revision.',summaries=out,sha={key:digest(d/key/'report.json') for key in ('joint_dimensions','joint_confirm','coordinate_control')},precommit=digest(ref),all_cases=dict(joint=a|b,coordinate=c)))

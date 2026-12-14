"""Post hoc volume errors for the locked Dev-Mine selections."""
from bench_manifest import SIM,read,lines,digest
import numpy as np,os
from iter16_transfer import load, k, I, OUT,pin
from iter14_volume import log_volume, predict
from iter9_selective import summary
from iter2_joint import NORM
os.umask(0o077)
source=OUT/'mine'
s=read(source/'report.json')
assert s['pairs']==digest(source/'paired.json') and not s['passed']
prev=I/'hull_volume_transfer/mine'
assert digest(prev/'paired.json')==read(prev/'report.json')['pairs']
q=read(source/'paired.json');p=read(prev/'paired.json')
assert sorted(p)==sorted(q) and all(p[i]['before']==q[i]['before'] for i in p)
ids=sorted(p)
r=summary(*[np.array([d[i]['after'][NORM] for i in ids]) for d in [p,q]])
params,model,weights,bank=load()
targets={x['id']:x for x in lines(SIM/'phase1_cases.jsonl') if x['split']=='dev_mine'}
assert targets.keys()==p.keys()
from iter2_index import query
x=np.stack([query(targets[i])[0] for i in ids])
a=predict(x,params)
b=k.forecast(k.design(x,params),bank,weights)
audit=I/'material_diagnostic_stable'
assert read(audit/'report.json')['shape']==digest(audit/'diagnostic_only.json')
shapes=read(audit/'diagnostic_only.json')
true=log_volume(np.asarray([shapes[i] or [np.nan]*7 for i in ids]))
mask=np.isfinite(true)
assert mask.sum()==199
m=summary(-abs(a[mask]-true[mask]),-abs(b[mask]-true[mask]))
print('change',r)
out=dict(previous_200=r,known=199,mae_before=-m['old'],mae_after=-m['new'],error_decrease=m['delta'],ci95=m['ci95'],
    factor_two_before=int(sum(abs(a-true)<=np.log(2))),factor_two_after=int(sum(abs(b-true)<=np.log(2))),
    scoring=digest(source/'report.json'),shape=digest(audit/'diagnostic_only.json'),scope='Post hoc on Dev-Mine after selector rejection')
print('audit',out['mae_before'],out['mae_after'],out['ci95'],out['factor_two_before'],out['factor_two_after'])
pin(I/'kernel_diagnostic/report.json',out)

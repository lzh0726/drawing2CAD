import numpy as np
from iter19_rank import OUT,PAIRS,read,digest,NFIT,pin
r=read(OUT/'report.json')
assert r['seal']==digest(OUT/'sealed.json')
s=read(OUT/'sealed.json')
assert all(digest(OUT/(k+'.npz'))==v for k,v in s['weights'].items())
assert digest(PAIRS/'labels.json')==read(PAIRS/'report.json')['labels']
rows=read(PAIRS/'labels.json')[NFIT:]
assert [t['i'] for t in rows]==s['queries']
y=np.array([t['scores'] for t in rows])[:,:,0]
idx=np.arange(len(y))
oracle=y.max(1)
choices=s['choices']
res={}
for key,num in choices.items():
 actual=y[idx,num]
 regret=oracle-actual
 res[key]=dict(score=float(actual.mean()),exact=int((regret<=1.e-6).sum()),loss_gt_0p10=int((regret>.10).sum()),
               loss_gt_0p30=int((regret>.30).sum()),loss=float(regret.sum()),large_loss=float(regret[regret>.30].sum()))
stack=np.stack([y[idx,choices[key]] for key in ('squared','kernel','uniform','weighted')])
diff=stack.max(0)-stack.min(0)
anchor=y[idx,choices['kernel']]
report=dict(seal=r['seal'],n=len(rows),diagnostic='Post hoc on train only. No deployment of truth selection.',
            methods=res,oracle=float(oracle.mean()),consensus_ceiling=float(stack.max(0).mean()),
            shared_deficit=float((oracle-stack.max(0)).mean()),disagree=int((diff>1.e-6).sum()),
            high_disagree=int((diff>.10).sum()),price_of_unanimous_errors=float((oracle-anchor)[diff<=1.e-6].sum()/len(y)))
pin(OUT/'gaps.json',report)
print(report)

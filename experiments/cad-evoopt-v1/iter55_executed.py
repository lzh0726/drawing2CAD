"""Compare actual accepted cut steps against the diagnostic planned trajectories."""
from bench_manifest import read,digest
from iter55_trial import pilot,OUT
from iter55_stats import summarize
import numpy as np, json
source=read(OUT/'report.json')
assert digest(OUT/'report.json')=='28b098f844ebf9089ce6158eda9a930277f50d0b572c036e3f974139c3ed0bb3'
assert digest(OUT/'paired.json')==source['pairs'] and digest(OUT/'sealed.json')==source['seal'] and digest(OUT/'protocol.json')==source['protocol']
samples=read(OUT/'protocol.json')['sample']
cases=read(OUT/'paired.json')
grid=np.load(pilot.s.NEW,mmap_mode='r',allow_pickle=False)
seal=read(OUT/'sealed.json')
changes=[]
for i,(t,r) in enumerate(zip(samples,cases,strict=True)):
 src=OUT/'blind'/f'{i:02d}.json'
 assert digest(src)==seal['rows'][i]
 size=len(read(src)['rounds'])
 if size==1+len(t['same']):continue
 a,b=grid[[t['q'],t['candidate']]].astype(float)/255
 skip=pilot.apply(b,[t['first'],*t['same']][:size])
 plan=pilot.apply(b,[t['first'],*t['same']])
 scores=pilot.aligned(a[None],np.stack([b,skip,plan])[None])[0]
 assert abs(scores[2]-scores[0]-r['proxy_delta'])<1.e-8
 r['proxy_delta']=float(scores[1]-scores[0])
 changes.append(dict(planned=float(scores[2]-scores[0]),executed=r['proxy_delta'],rounds=size,reason=r['status']))
stats=summarize(cases)
assert len(changes)==3 and stats['weighted']['after_vs_before']==source['weighted']['after_vs_before']
print(json.dumps(dict(parent=digest(OUT/'report.json'),rollbacks=changes,strata={k:v['proxy'] for k,v in stats['strata'].items()},weighted=stats['weighted']['proxy'])))

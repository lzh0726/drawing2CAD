"""Reproduce the Dev60 pairwise analysis on sealed OCCT results only. Writes JSON to stdout."""
from pathlib import Path
import json, numpy as np
from collections import Counter
from bench_manifest import RUN,digest,read
from iter2_joint import NORM,RAW,FIELDS
b=RUN/'no_retrieval'
out=b/'dev_proposals_union_v1'
summ=read(out/'summary.json')
assert digest(out/'details.json')==summ['details']
parents={}
for name,folder in [('p32','dev_programs32_v1'),('p64','dev_programs64_v1'),('extra','dev_complex64_v1')]:
 p=b/folder/'paired.json'
 assert digest(p)==summ['scores'][name]
 parents[name]=read(p)
lock=read(out/'sealed.json')
assert digest(out/'sealed.json')==summ['seal']
x=lock['rows']
d={}
for i in sorted(x):
 r=x[i]
 d[i]={k:parents[t][i][j] for k,(t,j) in r.items()}
 d[i]['C']=parents['p32'][i]['C']
def v(a,k=NORM):return np.array([p[a][k] for p in d.values()],float)
def paired(a,c):
 t=v(a)-v(c)
 r=v(a,RAW)-v(c,RAW)
 boot=np.random.default_rng(42).integers(60,size=(10000,60))
 return dict(change=t.mean(),ci=np.quantile(t[boot].mean(1),[.025,.975]).tolist(),raw_delta=r.mean(),raw_ci=np.quantile(r[boot].mean(1),[.025,.975]).tolist(),wins=int((t>1e-6).sum()),losses=int((t< -1e-6).sum()),major=int(((v(c)>=.78)&(t<-.08)).sum()))
paireds={a+'_vs_'+c:paired(a,c) for a,c in [('union','C'),('union','baseline'),('union','p32'),('union','p64'),('union','high'),('p64','p32')]}
def sel(k):
 t,j=x[k]['union'];return 'prior' if j=='anchored' else t+'_'+j.rstrip('0123456789')
def record(i):
 return [i[:8],sel(i),*[round(d[i][k][NORM],6) for k in ['C','baseline','p32','p64','high','union']],*[round(d[i][k][RAW],6) for k in ['p32','union']]]
print(json.dumps(dict(paired=paireds,choices=dict(Counter(map(sel,d))),schema=['id','chosen','C','anchored','p32','p64','high','union','raw_p32','raw_union'],cases=[record(i) for i in d])))

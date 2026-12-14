from bench_manifest import RUN, SIM, MAN, read, lines, digest, publish
from pathlib import Path
from evo_search import rank_key
from statistics import mean
from collections import Counter
p=RUN/'bench/base/A'
d=RUN/'diagnostics/dev_k6'
dev={e['id']:e for e in read(d/'report_60.json')['cases']}
assert set(dev)=={r['id'] for r in lines(MAN/'image_dev.jsonl')}
seals=read(p/'sealed.json')
assert len(seals['rows'])==120
rows=[]
for sid,r in dev.items():
 scored=read(p/sid/'winning.json')
 files=[p/sid/f'a{k}.json' for k in range(6)]
 receipt=read(d/'sealed'/(sid+'.json'))
 assert [digest(f) for f in files]==receipt['hashes']
 v=[read(f) for f in files]
 assert abs(r['metrics']['oracle_all']-max(r['values']))<1e-12
 a=r['choice']['v2']
 assert v[a]['code']==scored['winner']['code']
 valid=[i for i in range(6) if v[i]['valid_single']]
 branches=[next(i for i in valid if v[i]==branch) for branch in scored['branches']]
 assert branches[0]==a and len(branches) in (1,2)
 unpicked=[i for i in valid if v[i]['structure']!=v[a]['structure']]
 extra=[] if len(branches)==2 or not unpicked else [min(unpicked,key=lambda i:rank_key(v[i]))]
 score=lambda ids:max(r['values'][i] for i in ids)
 rows.append(dict(id=sid,n_branches=len(branches),has_extra=bool(extra),n_structures=len(set(v[i]['structure'] for i in valid)),selected=r['values'][a],oracle=score(valid),branch_ceiling=score(branches),extra_ceiling=score(branches+extra),single_shape_ceiling=score([i for i in valid if v[i]['structure']==v[a]['structure']])))
def context(rr):
 return dict(n=len(rr),one_branch=sum(r['n_branches']==1 for r in rr),can_add_branch=sum(r['has_extra'] for r in rr),selected=mean(e['selected'] for e in rr),branch_ceiling=mean(e['branch_ceiling'] for e in rr),extra_ceiling=mean(e['extra_ceiling'] for e in rr),same_structure_ceiling=mean(e['single_shape_ceiling'] for e in rr),oracle=mean(e['oracle'] for e in rr),over060=sum(e['branch_ceiling']>=.60 for e in rr),over060_extra=sum(e['extra_ceiling']>=.60 for e in rr))
res={'all':context(rows),'below060_all':context([r for r in rows if r['oracle']<.60]),'available_but_missed':context([r for r in rows if r['selected']<.60<=r['oracle']])}
print(res)
print('structures',dict(Counter(r['n_structures'] for r in rows)))
publish(d/'branch_ceiling.json',dict(stage_A_sha256=digest(p/'sealed.json'),dev_sha256=digest(d/'report_60.json'),scope='Dev-Evolve only. Before visual refinements. Reference upper bounds, not selectable answers or completed Stage B results.',summary=res,cases=rows))

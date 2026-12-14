"""Post-score diagnostic only. This file never ranks formal test candidates."""
from pathlib import Path
from bench_manifest import RUN, read, digest
from iter2_joint import NORM, pin
from statistics import mean

src=RUN/'iteration2/spatial_mine200'
report=read(src/'report.json')
assert report['seal']==digest(src/'sealed.json') and report['protocol']==digest(src/'protocol.json')
assert len(read(src/'sealed.json'))==report['n']==200 and report['timeouts']==0
assert all(digest(Path(k))==v for k,v in read(src/'protocol.json')['scripts'].items())
x=read(src/'paired.json')
assert set(x)=={r['id'] for r in read(src/'sealed.json')}
y={k:[r[k][NORM] for r in x.values()] for k in report['methods']}
for k,v in y.items():
    assert abs(mean(v)-report['methods'][k]['mean'][NORM])<1e-9
d=[a-b for a,b in zip(y['spatial'],y['value'])]
filtered={str(t):dict(gain=sum(z>t for z in d),loss=sum(z< -t for z in d),
           gain_sum=sum(z for z in d if z>t),loss_sum=sum(z for z in d if z< -t)) for t in (1e-6,.1,.2,.3)}
pin(RUN/'iteration2/spatial_breakdown/report.json',dict(paired=digest(src/'paired.json'),
    stats=digest(src/'report.json'),n=len(x),absolute_delta=filtered,
    near_best={k:sum(a-b<1e-6 for a,b in zip(y['oracle'],y[k])) for k in ('first','value','spatial')},
    paired_upper=mean(max(a,b) for a,b in zip(y['value'],y['spatial']))))

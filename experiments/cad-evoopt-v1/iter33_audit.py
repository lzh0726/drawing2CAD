"""Read only sealed Dev60 selections and quantify which improvements were lost."""
from iter33_rank import OUT,read,digest,protocol,GEO,PRIOR,DEV,NORM,family
import json
r=read(OUT/'report.json')
assert r['status']=='completed' and r['seal']==digest(OUT/'sealed.json')
assert r['protocol']==digest(OUT/'protocol.json') and protocol()==read(OUT/'protocol.json')
assert read(GEO/'report.json')['pairs']==digest(DEV/'paired.json')
assert read(PRIOR/'report.json')['pairs']==digest(PRIOR/'paired.json')
plans=read(OUT/'sealed.json')['choices']
history=read(PRIOR/'paired.json')
rows={q['id']:q['metrics'] for q in read(DEV/'paired.json')}
assert len(plans)==60 and plans.keys()==history.keys()==rows.keys()
D={}
for i,s in plans.items():
    a=s['before']
    if a=='rotated':rows[i][a]=history[i]['combined']
    assert rows[i][a]==history[i]['combined']
    b=s['picks']['joint']
    if 'estimated' not in s:continue
    estimates=s['estimated']
    truth={k:rows[i][k][NORM] for k in estimates}
    upper=max(truth,key=truth.get)
    best=max(s['eligible'],key=truth.get)
    loss=truth[upper]-truth[best]
    improvement=truth[best]-truth[a]
    change=truth[b]-truth[a]
    def record(t,x):D.setdefault(t,[]).append(x)
    record('missed_by_reg', loss)
    record('old_to_best',improvement)
    record('remainder',truth[best]-truth[b])
    if a!=b:
        record(family(a)+'_to_'+family(b),change)
        record('swaps',change)
    if improvement>1e-6:
        def arg(m):
            return max(s['eligible'],key=lambda k:estimates[k][m])
        m1=arg('geometry');m2=arg('kernel')
        if abs(truth[b]-truth[best])<1e-6:t='hit'
        elif a!=b:t='other'
        elif m1!=m2:t='conflict'
        elif m1==a:t='incumbent'
        else:t='margin'
        record('opportunity_'+t,truth[best]-truth[b])
    else:
        record('stable_loss',truth[a]-truth[b])
assert abs(sum(D.get('swaps',[]))-r['groups']['joint']['metrics'][NORM]['delta']*60)<1e-9
z={k:dict(n=len(d),positive=sum(t>1e-6 for t in d),negative=sum(t< -1e-6 for t in d),gain=float(sum(d)),low=min(d),high=max(d)) for k,d in sorted(D.items())}
if __name__=='__main__':
    print(json.dumps(dict(source=digest(OUT/'report.json'),opportunities=z),allow_nan=False))

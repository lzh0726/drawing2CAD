from iter18_mine import OUT as d,ORIG,NORM,FIELDS,summary,pin
import numpy as np
if (d/'report.json').exists():
 r=read(d/'report.json')
 lock=read(d/'sealed.json')
 assert digest(d/'sealed.json')==r['seal'] and digest(d/'paired.json')==r['pairs'] and lock['protocol']==r['protocol']
 scores=read(d/'paired.json')
 categories={}
 plans={v['id']:read(d/'blind'/(v['id']+'.json'))['plans'] for v in lock['rows']}
 def arr(k,ids):return np.array([scores[i][k][NORM] for i in ids])
 for p,g in [(0,0),(1,0),(0,1),(1,1)]:
    ids=sorted(i for i,u in plans.items() if (u['pose']!=u['base'])==p and (u['guarded']!=u['base'])==g)
    a,b,c,d1=[arr(k,ids) for k in ('base','pose','guarded','combined')]
    categories[str(p)+str(g)]=dict(combined=summary(a,d1),pose_vs_agreement=summary(c,b),net_contribution=float((d1-a).sum()/200))
 ids=sorted(plans)
 old,new=arr('base',ids),arr('combined',ids)
 stable=old>=.78
 s=dict(seal=r['seal'],cases=categories,baseline_mastered=int(stable.sum()),
      mastered_at_risk=int(np.sum(stable&(new<old-.08))),net_hurt30=int((new<old-.30).sum()),
      net_gain30=int((new>old+.30).sum()),n=int(len(old)))
 assert abs(sum(c['net_contribution'] for c in categories.values())-r['methods']['combined'][NORM]['delta'])<1e-9
 pin(d/'overlap.json',s)
 print('fixed',s['baseline_mastered'],s['mastered_at_risk'],s['net_gain30'],s['net_hurt30'])
 for k,v in categories.items():print(k,v['combined']['n'],v['net_contribution'],v['combined']['gains'],v['combined']['losses'],v['pose_vs_agreement']['delta'])

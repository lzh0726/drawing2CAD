from iter33_controls import simulate,plans,rows,NORM,SCALE,RAW
from iter33_rank import m,digest,read,OUT,summary,np
import json
data=read(m.OUT/'sealed.json')
assert digest(m.OUT/'sealed.json')==read(m.OUT/'report.json')['seal']
assert digest(m.OUT/'report.json')==read(OUT/'sealed.json')['source']
arms={}
examples=[]
for name,protect,margin in [('locked',True,True),('no_registration',False,True),('no_margin',True,False),('neither',False,False)]:
    picks={}
    blocked=[]
    for i,s in plans.items():
        a=s['before']
        b=simulate(s,protect,margin)
        def fill(k):return data['values'][data['groups'][i]['keys'][k]]['geo'][0]
        stop=abs(fill(a)-fill(b))>=.20
        if stop:blocked.append(rows[i][b][NORM]-rows[i][a][NORM])
        picks[i]=a if stop else b
        if name=='no_registration' and rows[i][b][NORM]-rows[i][a][NORM]<-.50:
            examples.append(dict(dev=i[:8],before=[fill(a),rows[i][a][NORM]],after=[fill(b),rows[i][b][NORM]],
                                 scores={k:[s['estimated'][x][k] for x in (a,b)] for k in ('geometry','kernel','reg')}))
    def metric(f):
        x,y=np.array([[rows[i][s['before']][f],rows[i][picks[i]][f]] for i,s in plans.items()]).T
        return summary(x,y)
    arms[name]=dict(blocked=len(blocked),prevented=sum(x< -1.e-6 for x in blocked),lost=sum(x>1.e-6 for x in blocked),
                    norm=metric(NORM),raw=metric(RAW)['new'],scale=metric(SCALE)['new'])
print(json.dumps(dict(source=digest(OUT/'report.json'),examples=examples,arms=arms,posthoc=True),allow_nan=False))

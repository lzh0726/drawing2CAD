"""Post-hoc sensitivity on Dev60 only. Never used by the locked validation run."""
import json
from iter33_audit import plans,rows
from iter33_rank import NORM,RAW,SCALE,OUT,read,digest,summary,np,MARGIN,SIL_DROP

def simulate(s,protect,margin):
    a=s['before']
    candidates=s['estimated']
    eligible=[k for k,c in sorted(candidates.items())
              if not protect or c['reg']>=candidates[a]['reg']-SIL_DROP]
    def pick(field):
        w=max(eligible,key=lambda k:candidates[k][field])
        delta=candidates[w][field]-candidates[a][field]
        return w if delta>0 and (not margin or delta>=MARGIN) else a
    x=pick('geometry')
    return x if x==pick('kernel') else a


def run():
    assert len(plans)==60 and all('estimated' in s for s in plans.values())
    out={}
    for protect,margin,arm in [(True,True,'locked'),(False,True,'no_registration'),
                               (True,False,'no_margin'),(False,False,'neither')]:
        choices={i:simulate(s,protect,margin) for i,s in plans.items()}
        if arm=='locked':
            assert all(s['picks']['joint']==choices[i] for i,s in plans.items())
            old=choices
        def compare(before,field):
            x=np.array([rows[i][before[i]][field] for i in plans])
            y=np.array([rows[i][choices[i]][field] for i in plans])
            return summary(x,y)
        start={i:s['before'] for i,s in plans.items()}
        out[arm]=dict(changes=sum(start[i]!=k for i,k in choices.items()),
                      norm=compare(start,NORM),paired_vs_locked=compare(old,NORM),
                      raw=compare(start,RAW)['new'],scale=compare(start,SCALE)['new'])
    assert out['locked']['norm']==read(OUT/'report.json')['groups']['joint']['metrics'][NORM]
    return dict(source=digest(OUT/'report.json'),posthoc=True,controls=out)


if __name__=='__main__':
    print(json.dumps(run(),allow_nan=False))

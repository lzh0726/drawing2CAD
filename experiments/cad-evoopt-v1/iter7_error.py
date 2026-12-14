"""Compare actual dimension repair with the known perturbations after the controlled trial."""
import numpy as np
from iter7_trial import WARM, ROOT, NORM, training, training_code, dimensions, read, digest, sha, pin

def measure():
    result=read(WARM/'report.json')
    for k,j in [('protocol','protocol'),('seal','sealed'),('paired','paired')]:
        assert result[k]==digest(WARM/(j+'.json'))
    assert result['n']==24 and result['timeouts']==0
    sealed={r['id']:r['file'] for r in read(WARM/'sealed.json')}
    metrics={r['id']:r for r in read(WARM/'paired.json')}
    rows=[]
    for img,before,_ in training():
        sid=img['id']
        rec=WARM/'blind'/(sid+'.json')
        assert digest(rec)==sealed[sid]
        r=read(rec)
        assert sha(before)==r['initial']
        codes=[training_code(img),before,r['code']]
        keys=[[v[2] for v in dimensions(code)] for code in codes]
        assert keys[0]==keys[1]==keys[2]
        truth,p,q=[np.array([v[1] for v in dimensions(code)]) for code in codes]
        assert np.all((p/truth>0)&(q/truth>0))
        wrong=np.abs(p/truth-1)>1.e-4
        assert int(wrong.sum()) in (1,2)
        old,new=np.abs(p/truth-1),np.abs(q/truth-1)
        d=metrics[sid]['after'][NORM]-metrics[sid]['before'][NORM]
        rows.append(dict(delta=d,old=old,new=new,wrong=wrong,ok=r['ok']))
    def group(g):
        old,new=[np.concatenate([r[k][r['wrong']] for r in g]) for k in ('old','new')]
        spill=np.concatenate([r['new'][~r['wrong']] for r in g])
        return dict(n=len(g),perturbed=len(old),other=len(spill),mean_error_before=float(old.mean()),
            mean_error_after=float(new.mean()),median_after=float(np.median(new)),
            closer=int((new<old-1.e-6).sum()),within_5pct=int((new<=.05).sum()),
            unperturbed_off_over_5pct=int((spill>.05).sum()),
            changed_other_cases=sum(bool((r['new'][~r['wrong']]>.05).any()) for r in g),
            delta=float(np.mean([r['delta'] for r in g])))
    report={k:group(part) for k,part in [('all',rows),('higher',[r for r in rows if r['delta']>1.e-6]),
            ('lower',[r for r in rows if r['delta']< -1.e-6]),('one',[r for r in rows if r['wrong'].sum()==1]),
            ('two',[r for r in rows if r['wrong'].sum()==2])]}
    assert report['all']['perturbed']==36 and abs(report['all']['delta']-result['metrics'][NORM]['delta'])<1.e-10
    pin(ROOT/'field_errors/report.json',dict(groups=report,source=digest(WARM/'report.json'),
         error='absolute relative error of the extracted CAD parameters, all 24, invalid perturbation unchanged'))
    return report

if __name__=='__main__':
    measure()

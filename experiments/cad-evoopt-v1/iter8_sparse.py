"""Does preferring a nearly equivalent one-parameter step prevent collateral damage?"""
import numpy as np
from pathlib import Path
from bench_manifest import RUN, read, digest
from iter2_joint import pin, sha
from iter7_field import accept
from iter7_trial import WARM, training, training_code, dimensions, prescribe

OUT=RUN/'iteration2/field_sparse'


def prefer(record):
    if not record['changed']:return record['delta']
    old=record['trials'][0]
    best=next(r for r in record['trials'] if r['z']==record['delta'])
    sparse=[r for r in record['trials'] if r['ok'] and sum(abs(z)>1.e-7 for z in r['z'])==1 and accept(old,r)
        and old['fit']-r['fit']>=.75*(old['fit']-best['fit'])]
    alt=min(sparse,key=lambda r:r['fit'],default=best)
    return alt['z']


def run():
    assert digest(WARM/'sealed.json')==read(WARM/'report.json')['seal']
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),trials=digest(WARM/'sealed.json'),
        rule='prefer a single accepted probe if it recovers at least 75 percent of the best six-view loss reduction',
        gate='at least 25 percent fewer >5 percent newly wrong dimensions without increasing mean perturbed error'))
    choices={}
    for r in read(WARM/'sealed.json'):
        f=WARM/'blind'/(r['id']+'.json')
        assert digest(f)==r['file']
        row=read(f)
        choices[r['id']]=dict(dense=row['delta'],sparse=prefer(row))
    pin(OUT/'sealed.json',choices)
    old={'dense':[],'sparse':[]}
    spill={'dense':[],'sparse':[]}
    vals=lambda c:np.array([v[1] for v in dimensions(c)])
    for img,code,_ in training():
        sid=img['id']
        row=read(WARM/'blind'/(sid+'.json'))
        assert sha(code)==row['initial']
        before=vals(code)
        truth=vals(training_code(img))
        mask=np.abs(before/truth-1)>1.e-4
        for k,z in choices[sid].items():
            guess=prescribe(code,{i:float(before[i]*np.exp(u)) for i,u in enumerate(z) if abs(u)>1.e-7})
            assert sha(guess) in {q['sha'] for q in row['trials']}
            errors=np.abs(vals(guess)/truth-1)
            old[k].extend(errors[mask].tolist())
            spill[k].extend(errors[~mask].tolist())
    def metrics(k):
        return dict(n=len(old[k]),mean_error=float(np.mean(old[k])),hit=sum(v<=.05 for v in old[k]),
              untouched=len(spill[k]),off=sum(v>.05 for v in spill[k]))
    a,b=metrics('dense'),metrics('sparse')
    prior=read(RUN/'iteration2/field_errors/report.json')['groups']['all']
    assert abs(a['mean_error']-prior['mean_error_after'])<1.e-9 and a['off']==prior['unperturbed_off_over_5pct']
    report=dict(n=len(choices),changed=sum(v['dense']!=v['sparse'] for v in choices.values()),dense=a,sparse=b,
        passed=b['off']<=.75*a['off'] and b['mean_error']<=a['mean_error'],
        seal=digest(OUT/'sealed.json'),protocol=digest(OUT/'protocol.json'))
    pin(OUT/'report.json',report)
    return report


if __name__=='__main__':
    run()

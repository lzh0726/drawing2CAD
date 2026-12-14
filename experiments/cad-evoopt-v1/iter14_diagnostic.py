"""Post-hoc sensitivity of a rejected training hypothesis. Dev-Mine only, no decisions exported."""
import os, numpy as np
from pathlib import Path
from iter14_transfer import OUT as ROOT, fit, prev, model, data, read, digest, lines, SRC, BANK, I, SIM, NORM, pin, sha, training_code
from iter14_volume import log_volume,compare

OUT=I/'hull_volume_diagnostic'


def run():
    src=ROOT/'mine'
    report=read(src/'report.json')
    assert not report['passed'] and report['seal']==digest(src/'sealed.json')
    assert report['pairs']==digest(src/'paired.json') and report['n']==200
    assert not (ROOT/'dev/sealed.json').exists()
    diag=I/'material_diagnostic_stable'
    assert digest(diag/'diagnostic_only.json')==read(diag/'report.json')['shape']
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),source=digest(src/'report.json'),
        truth=digest(diag/'diagnostic_only.json'),analysis='post hoc known volume. Never available to inference, no sample choices exported.',
        question='Does knowing true normalized volume improve the exact same frozen selector by >=.01, positive lower CI?'))
    db=model()
    _,median=prev.models()
    ids,peers,images=data(SRC)
    assert len(ids)==200 and digest(BANK/'retrieved.json')==read(BANK/'report.json')['retrieved']
    known=read(BANK/'retrieved.json')
    g=np.array([[known[t['id']] or median for t in peers[i]] for i in ids])
    a=np.arange(len(images)).reshape(-1,4)
    x,agree=fit.rank.extract(images,a)
    design=fit.rank.design(x,g,agree,'matched')
    z=fit.volume.predict(images,db['estimator'])
    extra=fit.extra_features(images,a,g,z)
    pred=z[a[:,0]]
    original=read(src/'sealed.json')
    sealed=read(src/'paired.json')
    active=[]
    for i in ids:
        items=read(SRC/'blind'/(i+'.json'))['candidates']
        active.append([k for k,t in enumerate(items) if t['ok']])
    def pick(cues):
        scores=fit.rank.base.predict(fit.augment(design,cues,'both'),db['both'])
        return [max(opts,key=lambda k:scores[j,k]) for j,opts in enumerate(active)]
    baseline=pick(extra)
    assert all(original[i]['after']==k for i,k in zip(ids,baseline))
    shapes=read(diag/'diagnostic_only.json')
    assert set(shapes)==set(ids)
    truth=log_volume(np.array([shapes[i] or [np.nan]*7 for i in ids]))
    ok=np.isfinite(truth)
    assert ok.sum()==199
    # Only this diagnostic substitutes one scalar. Keep the original if a label is unavailable.
    z_ref=np.where(ok,truth,pred)
    extra[:,:,-1]=compare(np.repeat(z_ref,3),g.reshape(-1,7)).reshape(-1,3)
    aided=pick(extra)
    fp=report['scoring']
    ids_step={r['id']:r['step_sha256'] for r in lines(SIM/'phase1_cases.jsonl') if r['split']=='dev_mine'}
    def score(i,k):
        code=training_code(peers[i][k])
        m=read(SRC/'scores'/(sha(ids_step[i]+fp+code)+'.json'))
        assert not m['timeout'] and m['valid_single']
        return m[NORM]
    base=np.array([score(i,k) for i,k in zip(ids,baseline)])
    old=np.array([sealed[i]['before'][NORM] for i in ids])
    assert all(abs(sealed[i]['after'][NORM]-v)<1.e-12 for i,v in zip(ids,base))
    changed=np.array([score(i,k) for i,k in zip(ids,aided)])
    observed=np.array([max(score(i,k) for k in row) for i,row in zip(ids,active)])
    assert abs(observed.mean()-read(SRC/'report.json')['methods']['oracle']['mean'][NORM])<1.e-8
    shifted=fit.summary(base,changed)
    error=np.abs(pred[ok]-truth[ok])
    volume=log_volume(g.reshape(-1,7)).reshape(-1,3)
    first_err=np.abs(volume[np.arange(len(ids)),[row[0] for row in active]][ok]-truth[ok])
    pin(OUT/'report.json',dict(n=len(ids),known=int(ok.sum()),metric=NORM,scope='Dev-Mine diagnostic only',
        mean_error_log=float(error.mean()),median_error_log=float(np.median(error)),first_error_log=float(first_err.mean()),
        r=float(np.corrcoef(pred[ok],truth[ok])[0,1]),within_factor2=int(sum(error<=np.log(2))),
        known_vs_estimated=shifted,known_vs_old=fit.summary(old,changed),truth_best=float(observed.mean()),
        diagnostic_effect=bool(shifted['delta']>=.01 and shifted['ci95'][0]>0),
        protocol=digest(OUT/'protocol.json')))


if __name__=='__main__':
    os.umask(0o077)
    os.nice(13)
    run()

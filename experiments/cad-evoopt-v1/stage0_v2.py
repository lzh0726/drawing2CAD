"""Choose a single operating point on 260 cases before replaying the prior 596 cases."""
from pathlib import Path
import fcntl
import json
import os
import hashlib
import numpy as np
from bench_manifest import RUN, digest, read, publish, write
from judge_v2 import matrix, KEYS
from stage0_stats import rank

S=RUN/'stage0'
LOCK=RUN/'stage0_v2_lock.json'
REPORT=RUN/'stage0_v2_confirmation.json'
TAUS=[.015,.020,.025,.030,.035]

def inputs(ids,folder,confirmed=False):
    for sid in ids:
        records=[]
        for p in sorted((folder/sid).glob('*.json')):
            r=read(p)
            if confirmed:
                body=r['payload']
                raw=json.dumps(body,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
                assert hashlib.sha256(raw).hexdigest()==r['digest']
                r=body
            else:
                assert r['protocol_sha256']==primary['protocol_sha256']
            assert r['id']==sid and r['key']==p.stem
            a=matrix(r['views']).mean(axis=0)
            assert abs(a[0]-r['legacy'])<1e-10
            records.append((a,float(r['norm_iou']),r['key']))
        if records:
            yield sid,np.array([r[0] for r in records]),np.array([r[1] for r in records]),[r[2] for r in records]
        else:
            yield sid,None,None,[]

def calibrate():
    protocol=read(S/'protocol.json')
    ids=sorted(sid for v in protocol['splits'].values() for sid in v)
    assert len(ids)==len(set(ids))==260
    grid=np.array([[i,j,k,20-i-j-k] for i in range(21) for j in range(21-i) for k in range(21-i-j)])/20.
    score=np.zeros((len(TAUS),len(grid)))
    hits=np.zeros_like(score)
    count=0
    for sid,x,y,keys in inputs(ids,S/'features'):
        assert len(keys)>0
        count+=len(keys)
        sil=x[:,0]
        ranks=x@grid.T
        for i,tau in enumerate(TAUS):
            picked=y[np.where((sil>=sil.max()-tau)[:,None],ranks,-np.inf).argmax(0)]
            score[i]+=picked
            hits[i]+=np.abs(picked-y.max())<=1e-6
    assert count==primary['candidate_rows']
    i,j=max(np.ndindex(score.shape),key=lambda ij:(score[ij],hits[ij],-ij[0]))
    best=dict(version='v2',weight_keys=list(KEYS),weights=grid[j].tolist(),tau_sil=TAUS[i],
              aggregation='eight view mean',rule='hard silhouette band, then weighted score, ascending SHA256 to resolve ties',
              objective='maximize mean selected Norm IoU, then top1, then narrower band',
              n_calibration=260,candidate_count=count,grid_size=int(score.size),calibration_mean=float(score[i,j]/260),
              calibration_top1=int(hits[i,j]),primary_sha256=digest(RUN/'stage0_judge_calibration.json'),
              implementation_sha256=digest(Path(__file__)),feature_sha256=digest(Path(__file__).with_name('vista_judge.py')),
              judge_sha256=digest(Path(__file__).with_name('judge_v2.py')),
              best_per_band=[{'tau':t,'calibration_mean':float(score[k].max()/260)} for k,t in enumerate(TAUS)])
    write(LOCK,(json.dumps(best,sort_keys=True,indent=2)+'\n').encode(),immutable=True)
    return best,set(ids)

def rho(y,s):
    a=rank(y); b=rank(s)
    a-=a.mean(); b-=b.mean()
    d=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/d) if d else 0.

def interval(vals):
    vals=np.asarray(vals)
    indices=np.random.default_rng(42).integers(0,len(vals),size=(10000,len(vals)))
    return np.quantile(vals[indices].mean(1),[.025,.975]).tolist()

def confirm(lock,cal_ids):
    prev=read(RUN/'stage0_rft_confirmation.json')
    ids=prev['ids']
    assert prev['status']=='completed' and len(ids)==len(set(ids))==596 and cal_ids.isdisjoint(ids)
    assert ids==read(S/'rft_confirmation_protocol.json')['ids']
    w=np.array(lock['weights']); tau=lock['tau_sil']
    cases=[]; pairs=[]; n=0
    for sid,x,y,keys in inputs(ids,S/'rft_confirmation',True):
        old=prev['case_details'][sid]
        r=dict(id=sid,n=len(keys),legacy=old['silhouette_iou'],v1=old['vista_iou'],v2=0.,oracle=old['oracle'])
        cases.append(r)
        if not keys:
            assert old['counts']['distinct_valid_codes']==0
            continue
        n+=len(y)
        sil=x[:,0]; b=int(sil.argmax()); keep=sil>=sil[b]-tau
        score=x@w
        k=int(np.where(keep,score,-np.inf).argmax())
        assert len(keys)==old['counts']['distinct_valid_codes'] and abs(y[b]-r['legacy'])<1e-10
        assert abs(max(y)-r['oracle'])<1e-10 and keep[k]
        r.update(v2=float(y[k]),n_inside=int(keep.sum()),sil_drop=float(sil[b]-sil[k]),winner=keys[k],legacy_key=keys[b])
        if old['eligible']:
            # All admissible candidates precede excluded ones. Within each tier, use J.
            ordering=(score+2*keep)
            pairs.append([float(abs(y[k]-max(y))<=1e-6),float(abs(y[b]-max(y))<=1e-6),rho(y,ordering),rho(y,sil)])
    assert n==2070 and len(pairs)==prev['comparable']==569
    m=np.array(pairs)
    gap=np.array([r['v2']-r['legacy'] for r in cases])
    drops=sum(r.get('sil_drop',0)>tau+1e-12 for r in cases)
    example,=[x for x in cases if x['id'].startswith('103a871c')]
    large=[r for r in cases if r['v2']<r['legacy']-.10]
    mean={k:float(np.mean([r[k] for r in cases])) for k in ('legacy','v1','v2','oracle')}
    allowed=mean['v2']>mean['v1'] or (mean['v2']>mean['legacy'] and drops==0 and example['v2']>=example['legacy']-1e-6)
    report=dict(status='completed',gate_passed=allowed,lock_sha256=digest(LOCK),policy=lock,
            cohort='596 excluded from calibration; previous results informed v2 design, so this is a retrospective replay',
            n=len(ids),candidate_count=n,comparable=len(m),means=mean,
            top1_v2=int(m[:,0].sum()),top1_legacy=int(m[:,1].sum()),top1_v1=round(prev['metrics']['vista']['top1']*len(m)),
            delta_vs_legacy=float(gap.mean()),delta_vs_legacy_ci95=interval(gap),
            delta_vs_v1_ci95=interval([r['v2']-r['v1'] for r in cases]),
            top1_delta_ci95=interval(m[:,0]-m[:,1]),rho_legacy=float(m[:,3].mean()),rho_v2=float(m[:,2].mean()),
            rho_delta_ci95=interval(m[:,2]-m[:,3]),outside_band_winners=drops,
            max_sil_drop=max(r.get('sil_drop',0) for r in cases),example_103a871c=example,
            remaining_norm_losses_above_0p10=len(large),worst_norm_delta=float(gap.min()),
            improved=int((gap>1e-6).sum()),worse=int((gap< -1e-6).sum()),
            official_scoring='cached frozen OCCT only',cases=cases)
    publish(REPORT,report)
    print({k:v for k,v in report.items() if k not in ('cases','policy','example_103a871c')})
    print('locked',tau,w,'example',[example[k] for k in ('legacy','v1','v2')])

if __name__=='__main__':
    os.umask(0o077)
    with (RUN/'stage0_v2.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        primary=read(RUN/'stage0_judge_calibration.json')
        confirm(*calibrate())

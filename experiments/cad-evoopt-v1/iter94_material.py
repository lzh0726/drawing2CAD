"""Blind directional material edits using only source cells and two frozen image estimates."""
from pathlib import Path
import os,fcntl
import numpy as np
import torch
from bench_manifest import read,digest
from iter66_voted import predictors,predict,check,s
from iter60_trial import state
import iter60_trial as job
import iter92_self as t
from iter79_large import paired

OUT=t.OUT.parent/'axis_material'
SOURCE='27fec79c5c9c5427b6867c92ce1a350d0aae2ccf2039bcd0b913e023f65e6427'


def decide(candidates,predictions):
    a,b=[t.agreement(x,candidates) for x in predictions]
    gain=np.minimum(a-a[:,:1],b-b[:,:1])
    assert np.isfinite(gain).all()
    return np.where(gain>.002,gain,0.).argmax(1)


@torch.inference_mode()
def blind(pairs,grid):
    models=predictors()
    check(models)
    photos=s.features()
    m,n,table=models
    results=[]
    for start in range(0,len(pairs),12):
        g=pairs[start:start+12]
        x=photos[g[:,0]]
        cand=np.stack([t.options(a) for a in grid[g[:,1]].astype(float)/255])
        chosen=decide(cand,predict(models,x))
        z=s.train.lift(torch.from_numpy(x),permuted=True)
        a=s.correct(m(z).sigmoid().numpy()*255,table).astype(float)/255
        b=n(z).sigmoid().numpy().astype(float)
        control=decide(cand,(a,b))
        results.extend(np.column_stack([g,chosen,control]).tolist())
        if start%120==0:state('blind',len(results))
    t.pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),decisions=results))


def assess(pairs,grid):
    lock=read(OUT/'sealed.json')
    rows=np.asarray(lock['decisions'])
    assert lock['protocol']==digest(OUT/'protocol.json') and rows.shape==(7714,6)
    assert np.array_equal(rows[:,:4],pairs) and np.all((rows[:,4:]>=0)&(rows[:,4:]<7))
    tables=[[],[]]
    for start in range(0,len(rows),20):
        r=rows[start:start+20]
        cand=np.stack([t.options(a)[[0,i,j]] for a,i,j in zip(grid[r[:,1]].astype(float)/255,r[:,4],r[:,5])])
        truth=grid[r[:,0]].astype(float)/255
        tables[0].extend(t.agreement(truth,cand))
        tables[1].extend(t.aligned(truth,cand))
        if start%200==0:state('score',start+len(r))
    results={}
    ok=True
    for label,arr in zip(('fixed','aligned'),tables):
        v=np.array(arr)
        assert v.shape==(len(rows),3) and np.isfinite(v).all() and v.min()>=0 and v.max()<=1.000001
        assert abs(v[:,0].mean()-read(t.OUT/'report.json')['metrics'][label]['original'])<1.e-8
        out=paired(v[:,[0,2,0]],v[:,[1,1,2]],pairs[:,1])
        results[label]=dict(means=v.mean(0).tolist(),over_original=out['raw'],over_shuffle=out['translated'],shuffle_gain=out['scaled'])
        ok &= out['raw']['delta']>=.005 and min(out[k]['ci95'][0] for k in ('raw','translated'))>0
    counts=[dict(zip(t.NAMES,np.bincount(rows[:,i],minlength=7).tolist())) for i in (4,5)]
    t.pin(OUT/'report.json',dict(status='completed',n=len(rows),passed=bool(ok),results=results,counts=counts,
        protocol=lock['protocol'],seal=digest(OUT/'sealed.json')))


def run():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert digest(t.OUT/'report.json')==SOURCE and read(t.OUT/'report.json')['passed']
    assert digest(t.OUT/'protocol.json')==read(t.OUT/'report.json')['protocol']
    assert all(digest(Path(k+'.py'))==h for k,h in read(t.OUT/'protocol.json')['scripts'].items())
    t.check()
    pairs,_=t.registered()
    grid=np.load(t.NEW,mmap_mode='r',allow_pickle=False)
    t.pin(OUT/'protocol.json',dict(scripts={k:digest(Path(k+'.py')) for k in ('iter94_material','iter92_self',
        'iter66_voted','iter79_large','iter32_lift')},source=SOURCE,
        scope='Frozen training screen only, no tuning. Source grid only before sealing. Control permutes views within query.',
        rule='Highest minimum gain above .002 across two estimates, else unchanged. Arms original, ordered views, shuffled.',
        gate='Both fixed and aligned gain >=.005, grouped lower 95% positive vs prior and vs permuted.'))
    if not (OUT/'sealed.json').exists():blind(pairs,grid)
    assess(pairs,grid)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(16)
    job.OUT=OUT
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('verify')
                run()
                state('completed',7714)
            except Exception:
                state('attention_required')
                raise

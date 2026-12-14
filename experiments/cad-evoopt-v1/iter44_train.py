"""Single-factor controlled training experiment on the auxiliary 9256 CADs, CPU only."""
import os,fcntl,time
from pathlib import Path
import numpy as np
import torch
from bench_manifest import read,digest,publish
from iter2_joint import pin
from iter36_confirm import LEARN as F,NEW,OUT as D
import iter32_fit as train
import iter40_calibrate as c
from iter41_half import OUT as HALF
from iter44_loss import check,partial

OUT=F.parent/'partial_overlap'


def state(phase,n=0):
    publish(OUT/'state.json',dict(pid=os.getpid(),phase=phase,n=n,at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


@torch.inference_mode()
def predict(net,x):
    return np.concatenate([net(train.lift(b)).sigmoid().numpy()*255 for b in x.split(12)])


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    state('check')
    toy=check()
    old=read(F/'report.json')
    proto=read(F/'protocol.json')
    assert old['status']=='completed' and old['protocol']==digest(F/'protocol.json')
    assert old['fit']['weights']==digest(F/'network.pt') and old['screen']==digest(D/'report.json')
    assert digest(NEW)==read(D/'report.json')['grid']['grid']
    assert all(digest(Path(f))==h for f,h in proto['files'].items())
    assert proto['epochs']==train.EPOCHS==5 and proto['batch']==train.BATCH==12 and proto['seed']==42
    assert old['fit']['split']==digest(F/'split.json')=='3244c2818c01e429c34d1ca72a2b126f2955e6973609d926f5c0a54336aae8ed'
    assert read(HALF/'report.json')['passed'] and digest(c.SOURCE)==read(c.OUT/'protocol.json')['baseline']
    split=read(F/'split.json')
    ids,aux=map(np.array,(split['train'],split['check']))
    p=np.array(read(c.PAIRS/'neighbors.json'))
    assert len(ids)==9256 and len(aux)==384 and len(set(ids)|set(aux))==9640
    assert not np.isin(np.r_[ids,aux],p[:,0]).any()
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),loss=digest(Path('iter44_loss.py')),
        baseline=digest(F/'report.json'),measure=digest(Path('iter40_calibrate.py')),split=digest(F/'split.json'),
        half=digest(HALF/'report.json'),toy=toy,seed=42,epochs=5,batch=12,
        intervention='Keep original Dice and same initialization, order, optimizer, architecture. Replace weighted BCE by 1 - sum(min)/sum(max) on nonempty targets.',
        gate='Paired soft overlap improvement over network >=.02 and lower95 positive, exceed half-calibration on overall and low-fill means. In both strata, median missed mass may increase at most .10 over network. No promotion without separate ranking.'))
    grid=np.load(NEW,mmap_mode='r',allow_pickle=False)
    present=grid.reshape(len(grid),-1).any(1)
    assert present[np.r_[ids,aux]].all() and not present[p[train.NFIT:,0]].any()
    x=torch.from_numpy(c.features())
    f=OUT/'network.pt'
    # The round-32 routine reads its loss and progress directory from its own module.
    train.OUT=OUT
    train.loss=partial
    if not (OUT/'fit.json').exists():
        state('fit')
        torch.manual_seed(42)
        net,curve=train.fit(x,grid,ids)
        tmp=f.with_suffix('.pending')
        torch.save(net.state_dict(),tmp)
        tmp.replace(f)
        pin(OUT/'fit.json',dict(weights=digest(f),loss=curve,protocol=digest(OUT/'protocol.json')))
    assert read(OUT/'fit.json')['weights']==digest(f)
    state('check_auxiliary')
    def estimate(file):
        model=train.Network()
        model.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
        return predict(model.eval(),x[aux])
    before=c.metrics(estimate(F/'network.pt'),grid[aux])
    after=c.metrics(estimate(f),grid[aux])
    gallery=read(c.BANK/'gallery.json')
    assert digest(c.BANK/'gallery.json')==read(c.SOURCE)['gallery']
    items,_,_=c.population()
    low=np.array([gallery[items[j]['id']][0]<=.3 for j in aux])
    assert low.sum()==112
    def stats(idx,k):
        assert abs(before[idx,0].mean()-read(c.SOURCE)[k]['paired']['new'])<1.e-6
        a=c.summary(before[idx,0],after[idx,0])
        b=read(HALF/'report.json')[k]['paired']['new']
        return dict(paired=a,over_half=float(a['new']-b),median_excess=float(np.median(after[idx,1])),
            median_missing=float(np.median(after[idx,2])),
            added_missing=float(np.median(after[idx,2])-np.median(before[idx,2])))
    out={k:stats(m,k) for k,m in dict(all=np.ones(384,bool),low=low,other=~low).items()}
    ok=(all(out[k]['paired']['delta']>=.02 and out[k]['paired']['ci95'][0]>0 and out[k]['over_half']>0
            for k in ('all','low')) and max(out[k]['added_missing'] for k in ('low','other'))<=.10)
    pin(OUT/'report.json',dict(status='completed',protocol=digest(OUT/'protocol.json'),passed=bool(ok),
        fit=read(OUT/'fit.json'),**out))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(14)
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                state('completed',384)
            except Exception:
                state('attention_required')
                raise

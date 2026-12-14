"""Keep half the original soft occupancy per cell. Unchanged evaluation from round 40."""
import os,fcntl,time
from pathlib import Path
import numpy as np
import torch
import iter40_calibrate as c
from iter40_calibrate import F,read,digest,publish,pin

OUT=F.parent/'half_calibration'


def state(phase,n=0):
    publish(OUT/'state.json',dict(pid=os.getpid(),phase=phase,n=n,at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def correct(x,t):
    return (.5*x+.5*t[c.bins(x)]).astype('float32')


@torch.inference_mode()
def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    state('verify')
    prev=read(c.OUT/'report.json')
    prot=read(c.OUT/'protocol.json')
    assert not prev['passed'] and prev['protocol']==digest(c.OUT/'protocol.json')
    assert prot['script']==digest(Path('iter40_calibrate.py')) and digest(c.SOURCE)==prot['baseline']
    assert prot['weights']==digest(F/'network.pt') and read(F/'fit.json')['split']==digest(F/'split.json')
    assert read(c.SOURCE)['gallery']==digest(c.BANK/'gallery.json')
    assert digest(c.NEW)==read(c.D/'report.json')['grid']['grid']
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),source=digest(c.OUT/'report.json'),
        design='One change only: arithmetic midpoint of raw and calibrated occupancy. Same 384 six folds, controls and thresholds. Exploratory.',
        gate=prot['gate']))
    ids=np.array(read(F/'split.json')['check'])
    items,train,_=c.population()
    assert len(ids)==len(set(ids))==384 and np.isin(ids,train).all()
    assert not np.isin(ids,np.asarray(read(c.PAIRS/'neighbors.json'))[:,0]).any()
    gallery=read(c.BANK/'gallery.json')
    low=np.array([gallery[items[j]['id']][0]<=.3 for j in ids])
    assert low.sum()==112
    state('check')
    model=c.Network()
    model.load_state_dict(torch.load(F/'network.pt',map_location='cpu',weights_only=True))
    model.eval()
    x=torch.from_numpy(c.features()[ids])
    pred=np.concatenate([model(c.lift(b)).sigmoid().numpy()*255 for b in x.split(12)])
    y=np.load(c.NEW,mmap_mode='r',allow_pickle=False)[ids]
    fold=np.random.default_rng(42).permutation(len(ids))%6
    after=np.full_like(pred,np.nan)
    full=np.full_like(pred,np.nan)
    for k in range(6):
        test=fold==k
        t=c.table(pred[~test],y[~test])
        full[test]=t[c.bins(pred[test])]
        after[test]=correct(pred[test],t)
    assert np.isfinite(after).all() and np.allclose(after,.5*pred+.5*full,atol=1.e-5)
    raw=c.metrics(pred,y)
    previous=c.metrics(full,y)
    new=c.metrics(after,y)
    ctrl=c.metrics(c.mass_only(pred,after),y)
    groups=dict(all=np.ones(len(y),bool),low=low,other=~low)
    outputs={k:c.group(raw,new,ctrl,idx) for k,idx in groups.items()}
    for k,idx in groups.items():
        assert np.isclose(previous[idx,0].mean(),prev[k]['paired']['new'],atol=1.e-7)
    ok=(all(outputs[q]['paired']['delta']>=.02 and outputs[q]['paired']['ci95'][0]>0 for q in ('all','low'))
        and outputs['all']['over_volume_only']['ci95'][0]>0
        and max(outputs[q]['added_missing'] for q in ('low','other'))<=.10)
    if ok:
        pin(OUT/'table.json',dict(values=c.table(pred,y).tolist(),split=digest(F/'split.json')))
    pin(OUT/'report.json',dict(status='completed',protocol=digest(OUT/'protocol.json'),passed=bool(ok),
        table=digest(OUT/'table.json') if ok else None,**outputs))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(14)
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as h:
        fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                state('completed',384)
            except Exception:
                state('attention_required')
                raise

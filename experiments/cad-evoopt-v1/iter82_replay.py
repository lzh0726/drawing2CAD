"""Rotate an asymmetric, verified training pair, holding material estimates fixed in its frame."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import fcntl,os
from pathlib import Path
import torch
import numpy as np
from bench_manifest import digest,read
from iter11_datum import offset
from iter11_pose import rotation,transform
from iter73_physical import phys,pin,setup,s
from iter82_mine import TRIAL,TRIAL_PROTOCOL,m,axes

OUT=TRIAL.parent/'rotated_replay'


def sample(items,pairs):
    assert digest(TRIAL/'protocol.json')==TRIAL_PROTOCOL
    seal=read(TRIAL/'sealed.json')
    assert seal['protocol']==TRIAL_PROTOCOL
    grid=np.load(s.NEW,mmap_mode='r',allow_pickle=False)
    for i,t in enumerate(read(TRIAL/'protocol.json')['sample']):
        q,j=t['q'],t['j']
        assert (q,j) in pairs
        key=items[j]['id']
        f=m.ix.CACHE/'neighbors'/key/'checked.json'
        if not f.is_file() or read(f)['status']!='valid':continue
        dst=TRIAL/'blind'/f'{i:03d}.json'
        assert digest(dst)==seal['rows'][i]
        r=read(dst)
        if r['status']!='accepted':continue
        src=m.vote.training_code(dict(id=key))
        if src!=r['original']:continue
        if any(np.array_equal(grid[j],m.vote.orient(grid[j],k)) for k in range(1,24)):continue
        asset=axes.sources({key:m.ix.query(items[j])[1]})[key]
        obs=m.vote.registered(dict(code=src,source=key,turn=0),*asset[:2])
        if obs is None:continue
        g,(c,d,_,_)=obs
        if not np.array_equal(g,grid[j]) or not (abs(abs(c/d)-.5)<1.e-5).any():continue
        return i,key,src,asset,g,c,d,t
    raise AssertionError('No training source with the required properties')


def run():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    phys.cp.OUT=OUT
    bridge=phys.cp.sandbox()
    for name in ('cad_worker_a6000.py','cad_worker_bridge.py'):
        assert digest(OUT/'sandbox'/name)==digest(TRIAL/'sandbox'/name)
    items,pairs,_=setup()
    i,key,src,asset,g,c,d,t=sample(items,pairs)
    q=t['q']
    photo=s.features()[q:q+1]
    target=axes.stretch.widths(items[q],photo[0,0])
    pred=[v[0] for v in m.vote.predict(m.vote.predictors(),photo)]
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),geometry=digest(Path('iter81_axes.py')),
        transfer=digest(Path('iter82_mine.py')),candidate=i,parents=digest(TRIAL/'sealed.json'),
        scope='First asymmetric accepted training pair with cached code, grid and zero endpoint. Fixed votes. No reference scores.'))
    def one(k):
        r=rotation(k)
        shift,anchored=offset(k,d,c)
        v=transform(src,k) if k else src
        if k:v+='\nresult = result.translate('+repr(tuple(shift.tolist()))+')'
        grid,geo=m.vote.registered(dict(code=v,turn=k,source=key),*asset[:2])
        center,dims,volume,_=geo
        assert np.array_equal(grid,m.vote.orient(g,k))
        assert np.allclose(center,r@c+shift) and np.allclose(dims,abs(r)@d)
        forecasts=[m.vote.orient(p,k) for p in pred]
        identity,_=axes.proposal(asset,k,grid,geo,axes.rotated(asset[2],k),forecasts)
        assert identity=='views'
        label,x=axes.proposal(asset,k,grid,geo,axes.rotated(target,k),forecasts)
        if not k:
            assert label=='proposed' and np.allclose(x,t['stretch'],rtol=0,atol=1.e-8)
        # Exact known change checks the transform even when the rotated split rejects the photo fit.
        known=abs(r)@t['stretch']
        text,scale,move=axes.program(v,geo,known)
        assert np.allclose(scale,abs(r)@t['variants'][0][0])
        aft=phys.execute(bridge,text)
        if not aft:return dict(turn=k,proposal=label,status='invalid')
        drift=max(abs(aft['center']-center-move).max(),abs(aft['dimensions']-dims*scale).max())/dims.max()
        volume_error=abs(aft['volume']/(volume*scale.prod())-1.)
        endpoints=abs(abs(c/d)-.5)<1.e-5
        endpoint_err=max(abs((aft['center']-np.sign(c)*aft['dimensions']/2)[endpoints]))/dims.max()
        ok=max(drift,endpoint_err)<=.002 and volume_error<=.02
        return dict(turn=k,proposal=label,status='ok' if ok else 'drift',endpoint=float(endpoint_err),drift=float(drift),
                    volume_error=float(volume_error),fit_diff=None if x is None else float(abs(x-known).max()))
    results=[]
    with ThreadPoolExecutor(3) as pool:
        for a in pool.map(one,range(24)):
            results.append(a)
            phys.state('rotation',len(results))
    pin(OUT/'rows.json',results)
    pin(OUT/'report.json',dict(status='completed',protocol=digest(OUT/'protocol.json'),pairs=digest(OUT/'rows.json'),
        n=24,passed=all(v['status']=='ok' for v in results),identical_no_change=24,
        states=dict(Counter(v['status'] for v in results)),proposals=dict(Counter(v['proposal'] for v in results)),
        maxima={f:max((v[f] for v in results if v.get(f) is not None),default=None) for f in ['endpoint','drift','volume_error','fit_diff']}))


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(13)
    phys.OUT=OUT
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                phys.state('prepare')
                run()
                phys.state('completed',24)
            except Exception:
                phys.state('attention_required')
                raise

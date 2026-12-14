"""Reuse five captured blind observations. No CAD scoring, no new model inputs."""
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock
from bench_manifest import digest,read,RUN
from iter2_joint import pin
import iter20_measurement_order as prior
import iter86_replay as guard

OUT=RUN/'iteration2/measurement_guard_check'


def run():
    expected=prior.check()
    src=prior.measure
    i,key,img,code,score,_,_,_=src.inputs()
    known=read(src.OUT/'report.json')
    events=[read(src.OUT/f'render{j}.json') for j in range(5)]
    bridge=SimpleNamespace(__file__=src.cp.OUT/'sandbox/cad_worker_bridge.py')
    order=prior.geo.load()[i]
    assert key not in order['valid'] and expected['id']==i and key==expected['key']
    assert len(events)==5 and sum(e['match'] for e in events)>=2
    assert (known['stable_measurement'] and known['protocol']==digest(src.OUT/'protocol.json'))
    def attempt(d,obs,v=score):
        fresh=deepcopy(order)
        callback=Mock(side_effect=obs)
        result=guard.complete(d,img,key,code,v,fresh,bridge,prior.geo.CUT,render=callback)
        return result,callback.call_count,fresh
    OUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        def evidence(name):
            path=Path(tmp)/name
            for phase in ('measure','retry'):
                f=Path(phase)/'cache'/(score['sha']+'.json')
                pin(path/f,read(src.G/f))
            return path
        folder=evidence('captured')
        (identity,receipt),n,recovered=attempt(folder,events)
        assert n==5 and recovered['fill'][key]==expected['fill']
        full=read(prior.OUT/'order.json')['order']
        assert all(full[f]==recovered[f] for f in ('hashes','valid','fill','high'))
        assert attempt(folder,[])==((identity,receipt),0,recovered)
        assert guard.complete(folder,img,key,code,score,recovered,bridge,prior.geo.CUT,render=None) is None
        for name in ('mismatch','insufficient','volume','identity','interrupted'):
            path=evidence(name)
            good=next(x for x in events if x['match'])
            obs=[deepcopy(good) for _ in range(5)]
            v=score
            if name=='mismatch':obs[-1]['match']=False
            if name=='insufficient':obs[1:]=[dict(single=False)]*4
            if name=='volume':obs[1]['volume'][0]*=1.25
            if name=='identity':v=dict(score,sha='wrong')
            if name=='interrupted':
                try:attempt(path,[*events[:2],InterruptedError()])
                except InterruptedError:pass
                else:raise AssertionError('Expected interruption')
                assert attempt(path,events[2:])==((identity,receipt),3,recovered)
                continue
            try:attempt(path,obs,v)
            except (RuntimeError,AssertionError) as err:
                if name=='identity':assert isinstance(err,AssertionError)
                else:assert str(err)=='No reproducible fill evidence'
            else:raise AssertionError('Expected rejection')
    pin(OUT/'report.json',dict(status='completed',passed=True,n=8,observations=len(events),
         matches=sum(e['match'] for e in events),source=prior.PROOF,
         scripts={f:digest(Path(f+'.py')) for f in ('iter20_measurement_check','iter20_measurement_order','iter86_replay','test_iter86_replay')},
         tests=['real fill and high-range flag','cache replay','existing good measurement unchanged','visual mismatch',
                'insufficient observations','inconsistent volume','wrong program','restart after two attempts']))
    print('PASS',8)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    run()

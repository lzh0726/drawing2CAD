"""Resume the same blind comparison with controlled quadrature in the volume check only."""
import fcntl,os
from pathlib import Path
import iter52_pool as p
import iter52_precise as precise
from iter52_pool import OUT,pin,read,digest


def resume():
    key=digest(OUT/'protocol.json')
    assert key=='dd4d7b9aa8b4ece3aea79655580e77630d171d63a2518b0f7592e0f0b880f3da'
    assert all(digest(Path(k+'.py'))==v for k,v in read(OUT/'protocol.json')['scripts'].items())
    meta=OUT/'quadrature.json'
    bridge=precise.bridge()
    worker=digest(OUT/'quadrature/cad_worker_a6000.py')
    assert worker=='7cc5cc1d329eb3d1a3f71a5e1a2c6dc28038461664ebd43f5d3f399dfc3fccb7'
    if not meta.exists():
        cache={f.name:digest(f) for f in (OUT/'blind').glob('*.json')}
        assert len(cache)==133 and not (OUT/'sealed.json').exists() and not any((OUT/'scores').iterdir())
        pin(meta,dict(prior=key,cache=cache,worker=worker,files={k:digest(Path(k)) for k in
            ('iter52_resume.py','iter52_precise.py')},diagnostic=dict(sorted_position=125,turn=1,
            old_relative_volume_error=.0001635065596991361,rechecked_relative_error=0.0),
            change='Same rotation and tolerance. For missing cache only, use Shape.Volume(1e-10) checked against 1e-8 in source and transformed frames. No change to rendering, selection or official scoring.'))
    r=read(meta)
    assert r['prior']==key and r['worker']==worker and all(digest(Path(k))==v for k,v in r['files'].items())
    def unchanged():
        assert all(digest(OUT/'blind'/k)==v for k,v in r['cache'].items())
    unchanged()
    frame=p.pose.frame
    p.pose.frame=lambda unused,program:frame(bridge,program)
    p.state('verify')
    p.prepare(*p.inputs())
    p.pose.frame=frame
    unchanged()
    pin(OUT/'recovery_seal.json',dict(recovery=digest(meta),seal=digest(OUT/'sealed.json')))
    p.assess(OUT,p.state)
    p.state('completed',200)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(13)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:resume()
            except Exception:
                p.state('attention_required')
                raise

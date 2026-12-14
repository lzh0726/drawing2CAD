"""Isolate rotation from variation between independent CAD program executions."""
import fcntl,importlib.util,os
from pathlib import Path
import numpy as np
from bench_manifest import write
import iter52_pool as p
from iter52_pool import OUT,read,digest,pin

KEY='7ef0eed6ca856765af0030090dadcbdd5092047f5f1d8f579d574c5e158c59ce'


def instrument():
    src=Path('geometry_sandbox')
    dst=OUT/'paired_rotation'
    w=(src/'cad_worker_a6000.py').read_text()
    a='    return extract_shape(ns["result"], cq)\n'
    b='            report = describe(shape)\n'
    assert w.count(a)==1 and w.count(b)==1
    w=w.replace(a,"""    initial, n = extract_shape(ns["before_turn"], cq)
    assert n == 1
    globals()["profile_before_turn"] = describe(initial)
"""+a).replace(b,b+'            report["before_turn"] = profile_before_turn\n')
    compile(w,'cad_worker_a6000.py','exec')
    write(dst/'cad_worker_a6000.py',w.encode(),immutable=True)
    f=dst/'cad_worker_bridge.py'
    write(f,(src/f.name).read_bytes(),immutable=True)
    spec=importlib.util.spec_from_file_location('rotation_bridge',f)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def pair(bridge,src):
    assert p.sha(src)==KEY and 'before_turn' not in src
    code=p.pose.transform(src+'\nbefore_turn = result',1)
    response=bridge.sandbox_run(dict(exec_render=True,code=code,render_views=False,cand_timeout=90),timeout=130)
    assert response['ok'] and response['report']['valid_single']
    after=response['report']
    before=after['before_turn']
    def profile(info):
        assert info['valid'] and info['volume']>0
        return np.array(info['dimensions']),np.array(info['center']),info['volume']
    d,c,v=profile(before)
    e,f,g=profile(after)
    delta,_=p.pose.offset(1,d,c)
    mat=p.pose.rotation(1)
    assert np.linalg.norm(delta)<1.e-6*d.max()
    assert np.allclose(e,abs(mat)@d,rtol=1.e-5,atol=1.e-5)
    assert np.allclose(f,mat@c+delta,atol=1.e-5*d.max()) and np.isclose(g,v,rtol=1.e-6)
    return {src:(d,c,v),p.pose.transform(src,1):(e,f,g)}


def control():
    bridge=instrument()
    extra=read(p.MINE/'admitted.json')['neighbors']
    item=extra[sorted(extra)[124]][1]
    assert item['turn']==1
    source=p.training_code(item)
    rows=[pair(bridge,source) for _ in range(3)]
    volumes=[[float(f[2]) for f in r.values()] for r in rows]
    return rows[0],volumes


def resume():
    key=digest(OUT/'protocol.json')
    assert key=='dd4d7b9aa8b4ece3aea79655580e77630d171d63a2518b0f7592e0f0b880f3da'
    assert all(digest(Path(k+'.py'))==v for k,v in read(OUT/'protocol.json')['scripts'].items())
    meta=OUT/'pair_check.json'
    p.state('same_solid')
    if not meta.exists():
        cache={f.name:digest(f) for f in (OUT/'blind').glob('*.json')}
        assert len(cache)==145 and not (OUT/'sealed.json').exists() and not any((OUT/'scores').iterdir())
        pin(meta,dict(prior=key,cache=cache,earlier=digest(OUT/'quadrature.json'),file=digest(Path(__file__)),
            affected=KEY,change='Only this unselected rotation failed because two CAD builds vary. Check 3 same-solid pairs before continuing. No change to scores or candidate rankings.'))
    prev=read(meta)
    assert prev['file']==digest(Path(__file__)) and prev['prior']==key
    def unchanged():
        assert all(digest(OUT/'blind'/k)==v for k,v in prev['cache'].items())
    unchanged()
    receipt=OUT/'same_solid.json'
    if not receipt.exists():
        frames,vols=control()
        pin(receipt,dict(pairs=vols,values={p.sha(k):[x.tolist(),y.tolist(),v] for k,(x,y,v) in frames.items()},
            script=digest(OUT/'paired_rotation/cad_worker_a6000.py'),meta=digest(meta)))
    measured=read(receipt)
    assert measured['meta']==digest(meta)
    original=p.pose.frame
    def frame(b,program):
        h=p.sha(program)
        if h not in measured['values']:return original(b,program)
        d,c,v=measured['values'][h]
        return np.array(d),np.array(c),v
    p.pose.frame=frame
    p.prepare(*p.inputs())
    p.pose.frame=original
    unchanged()
    pin(OUT/'recovery_seal.json',dict(recovery=digest(receipt),seal=digest(OUT/'sealed.json')))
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

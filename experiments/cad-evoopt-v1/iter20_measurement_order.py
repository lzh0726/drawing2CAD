"""Build and verify a blind fallback for the one unstable training program.
This script cannot select a model answer or touch a reference STEP.
"""
import fcntl,os,time
from pathlib import Path
from bench_manifest import digest,lines,read,publish
from iter2_joint import pin,sha
import iter20_measurement_check as measure
import iter20_geometry as geo

OUT=geo.ROOT/'measurement_order'
PROOF='a84f850d1c22ee7e892b22c660d74d3e69c424c740c2dad14acb30be2424c284'


def state(phase,**fields):
    publish(OUT/'state.json',dict(pid=os.getpid(),at=time.time(),phase=phase,
       start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**fields))


def check():
    root=measure.OUT
    assert digest(root/'report.json')==PROOF
    r=read(root/'report.json')
    assert r['stable_measurement'] and r['protocol']==digest(root/'protocol.json')
    assert r['supplement']==digest(root/'supplement.json')
    cfg=read(root/'protocol.json')
    assert cfg['source']==geo.PROTOCOL and cfg['script']==digest(Path(measure.__file__))
    shots=[]
    for j in range(5):
        p=root/f'render{j}.json'
        assert digest(p)==r['evidence'][j]
        shots.append(read(p))
    proof=read(root/'supplement.json')
    assert measure.recover(shots)==proof['fill'] and proof['sha']==cfg['training_program']
    assert read(geo.OUT/'protocol.json')==geo.protocol()
    return proof


def build():
    sample=check()
    i,k=sample['id'],sample['key']
    proof=read(measure.OUT/'protocol.json')
    visual=measure.N/'blind'/(i+'.json')
    assert proof['blind']==digest(visual)
    images=[r for r in lines(measure.MANIFEST) if r['id']==i]
    assert len(images)==1 and [digest(Path(f)) for f in images[0]['images']]==read(geo.DATA/'view_hashes.json')[i]
    neighbors=read(geo.ADMITTED)['neighbors'][i]
    hashes={j:sha(geo.training_code(p)) for j,p in zip(geo.KEYS,neighbors)}
    assert hashes[k]==sample['sha'] and hashes=={j:v['sha'] for j,v in read(visual)['original'].items() if v['ok']}
    fills={}
    for name,h in hashes.items():
        path=geo.OUT/'measure/cache'/(h+'.json')
        x=read(path)
        assert x['sha']==h
        if name==k:
            assert not x['ok'] and proof['measurement']==digest(path)
            assert proof['retry']==digest(geo.OUT/'retry/cache'/(h+'.json'))
            fills[name]=sample['fill']
        else:
            assert x['ok']
            fills[name]=x['fill']
    assert max(fills.values())-min(fills.values())>=geo.CUT
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),proof=PROOF,
        source=digest(geo.OUT/'protocol.json'),scope='Blind material completion; keep all original images, scoring and models.'))
    order=dict(hashes=hashes,valid=hashes,fill=fills,high=True)
    prior=geo.state
    try:
        geo.state=state
        geo.rank_high(images,lines(geo.ix.PARENT),{i:neighbors},{i:order})
    finally:
        geo.state=prior
    assert all(sorted(order[s])[-1]-sorted(order[s])[-2]>1e-6 for s in ('matched','kernel'))
    assert order['choice']==geo.proposal(order,geo.KEYS)
    pin(OUT/'order.json',dict(id=i,key=k,order=order))
    pin(OUT/'report.json',dict(status='completed',n=1,protocol=digest(OUT/'protocol.json'),
        source=PROOF,seal=digest(OUT/'order.json')))


def completed_orders(old):
    source=check()
    report=read(OUT/'report.json')
    assert report['source']==PROOF and report['seal']==digest(OUT/'order.json')
    assert report['protocol']==digest(OUT/'protocol.json')
    assert read(OUT/'protocol.json')['script']==digest(Path(__file__))
    fix=read(OUT/'order.json')
    i,k,new=fix['id'],fix['key'],fix['order']
    assert (i,k)==(source['id'],source['key']) and new['hashes']==old[i]['hashes']
    assert new['valid']==dict(old[i]['valid'],**{k:source['sha']})
    assert new['fill']==dict(old[i]['fill'],**{k:source['fill']})
    assert len(old)==512 and old[i]['high'] is False and new['high'] is True
    assert new['choice']==geo.proposal(new,geo.KEYS)
    return {**old,i:new}


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    os.umask(0o077)
    os.nice(16)
    OUT.mkdir(mode=0o700,parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('verify')
                build()
                state('completed',n=1)
            except Exception:
                state('attention_required')
                raise

"""Paired datum ablation: only translate prior, sealed training stretches."""
import os,fcntl
from pathlib import Path
import numpy as np
from bench_manifest import read,digest,write
from iter2_joint import pin,NORM,SCALE,RAW,FIELDS
from iter5_voxel import TRI,meshes,population
from iter73_physical import OUT as SRC,phys,analyze,affine

OUT=SRC.parent/'stretch_datum'
SOURCE='29af3f06e3c7696a88789389187a30a75a52725cb069b8688426d8f37faaa3b3'


def geometry(blob):
    v=np.frombuffer(blob,dtype=TRI,offset=84)['points'].astype(float)
    a,b=v.min((0,1)),v.max((0,1))
    assert np.all(b>a)
    return (a+b)*.5,b-a


def delta(c,d,scale):
    endpoint=np.abs(np.abs(c/d)-.5)<1.e-5
    return np.where(endpoint,np.sign(c)*.5*d*(scale-1),0.)


def check():
    c=np.array([5.,-8.,0.])
    d=np.array([10.,16.,4.])
    x=np.array([.9,1.2,1.3])
    assert np.allclose(delta(c,d,x),[-.5,-1.6,0.])
    assert np.allclose(delta(c,d,np.ones(3)),0.)
    assert np.allclose(delta(c+.1,d,x),0.)


def build(items,tests):
    seal=read(SRC/'sealed.json')
    need={r['peers'][0] for r in tests}
    boxes={j:geometry(b) for j,b in meshes(items,sorted(need))}
    assert boxes.keys()==need
    hashes=[]
    binding=digest(OUT/'protocol.json')
    for k,row in enumerate(tests):
        f=SRC/'blind'/f'{k:03d}.json'
        assert digest(f)==seal['rows'][k]
        prior=read(f)
        new=dict(k=k,protocol=binding,**{n:prior[n] for n in ['original','cut','final','status']},changed=False)
        if prior['status']=='accepted':
            c,d=boxes[row['peers'][0]]
            text,scale=affine(prior['original'],c,d,np.array(row['stretch']))
            assert text==prior['final']
            step=delta(c,d,scale)
            if np.max(np.abs(step))>1.e-7*d.max():
                new.update(final=text+'\nresult = result.translate('+repr(tuple(step.tolist()))+')',
                    changed=True,relative_offset=(step/d.max()).tolist())
        dst=OUT/'blind'/f.name
        pin(dst,new)
        hashes.append(digest(dst))
    pin(OUT/'sealed.json',dict(rows=hashes,protocol=binding))


def run():
    check()
    assert digest(SRC/'report.json')==SOURCE
    r=read(SRC/'report.json')
    assert r['n']==96 and r['accepted']==93 and r['timeouts']==0
    assert r['seal']==digest(SRC/'sealed.json') and r['pairs']==digest(SRC/'paired.json')
    assert r['protocol']==digest(SRC/'protocol.json')==read(SRC/'sealed.json')['protocol']
    lock=read(SRC/'protocol.json')
    assert all(digest(Path(k+'.py'))==v for k,v in lock['scripts'].items())
    items,train,_=population()
    tests=lock['sample']
    train=set(train)
    assert len(tests)==96 and all(t['q']!=t['peers'][0] and {t['q'],*t['peers']}<=train for t in tests)
    pin(OUT/'protocol.json',dict(source=SOURCE,script=digest(Path(__file__)),sample=tests,
        treatment='Only translate a verified free stretch. Preserve endpoints within 1e-5 of zero in relative extent units. No target datum.',
        gate='Over free stretch, positive lower95 Raw change, no Norm loss. Over prior cuts, pass unchanged trial 73 gate. No timeouts, losses in validity or drift >1e-4 in Scale or translation-aligned IoU.'))
    if not (OUT/'sealed.json').exists():build(items,tests)
    for f in (SRC/'scores').glob('*.json'):write(OUT/'scores'/f.name,f.read_bytes(),immutable=True)
    phys.state('occt')
    rows,fp=phys.assess(items,tests)
    assert fp==r['scoring']
    old=read(SRC/'paired.json')
    changed=[]
    for k,(a,b) in enumerate(zip(rows,old,strict=True)):
        assert all(a[key]==b[key] for key in ('label','status','original','cut'))
        if read(OUT/'blind'/f'{k:03d}.json')['changed']:changed.append(k)
        else:assert a['final']==b['final']
    # Preserve sample weights even for unchanged examples.
    diff=np.array([[a['final'][f]-b['final'][f] for f in FIELDS] for a,b in zip(rows,old)])
    drift={f:float(np.abs(diff[:,FIELDS.index(f)]).max()) for f in (SCALE,'iou_translation_aligned')}
    free=analyze([dict(a,cut=b['final'],original=b['final']) for a,b in zip(rows,old)],lock['pops'])
    prior=analyze(rows,lock['pops'])
    ok=(prior['passed'] and free['weighted'][RAW]['ci95'][0]>0 and free['weighted'][NORM]['delta']>=0
        and max(drift.values())<=1.e-4 and diff[:,FIELDS.index('valid_single')].min()>=0)
    pin(OUT/'report.json',dict(n=96,status='completed',protocol=digest(OUT/'protocol.json'),
        seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json'),scoring=fp,passed=bool(ok),
        changed=len(changed),max_drift=drift,over_free=free['weighted'],over_cuts=prior['weighted'],
        timeouts=prior['timeouts'],raw_up=int((diff[:,FIELDS.index(RAW)]>1.e-6).sum()),
        raw_down=int((diff[:,FIELDS.index(RAW)]< -1.e-6).sum())))


if __name__=='__main__':
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(13)
    phys.OUT=OUT
    for folder in ('scores','blind'):(OUT/folder).mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                phys.state('verify')
                run()
                phys.state('completed',96)
            except Exception:
                phys.state('attention_required')
                raise

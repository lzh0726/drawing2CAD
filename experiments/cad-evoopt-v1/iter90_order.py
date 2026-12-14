"""Check whether resizing before choosing beats choosing first and resizing only the winner."""
from pathlib import Path
import os
import numpy as np
from bench_manifest import RUN,read,digest
from iter2_joint import pin
from iter79_large import paired

D=RUN/'iteration2'
OUT=D/'choose_then_fit'
PROTOS={'resize_pool':'d1700269f097a1af365749e4aac4c2d01aee38f15596b2934a120f292a1eb4b8',
        'held_rerank':'74a2c5def774228efa95c4c807eb6660f3fe07b4302fd65f712457f65a4537bd'}


def compare(pool,anchor,old,new,base,fit):
    ix=np.arange(len(pool))
    groups=np.asarray(pool)[ix,1+anchor]
    a,b,c=base[ix,old],fit[ix,old],fit[ix,new]
    assert np.array_equal(b[old==new],c[old==new])
    s=paired(np.stack([a,b,a],1),np.stack([b,c,c],1),groups)
    assert abs(s['scaled']['delta']-s['translated']['delta']-s['raw']['delta'])<1e-9
    return dict(rank_only=float(a.mean()),rank_then_fit=float(b.mean()),fit_then_rank=float(c.mean()),
        resize_winner=s['raw'],change_order=s['translated'],both=s['scaled'],changed_winner=int((old!=new).sum()),
        actual_resize_if_chosen_first=int((abs(a-b)>1.e-6).sum()))


def run(source):
    p=D/source
    assert digest(p/'protocol.json')==PROTOS[source]
    if not (p/'report.json').exists():return
    r=read(p/'report.json')
    assert r['status']=='completed' and r['protocol']==PROTOS[source]
    assert r['pairs']==digest(p/'paired.json') and r['seal']==digest(p/'sealed.json')
    assert read(p/'sealed.json')['protocol']==PROTOS[source]
    plan,rows,data=read(p/'protocol.json'),read(p/'sealed.json')['rows'],read(p/'paired.json')
    a,b=np.array(data['original']),np.array(data['fitted'])
    assert a.shape==b.shape==(r['n'],3) and all(x['i']==i for i,x in enumerate(rows))
    assert all(np.isfinite(z).all() and z.min()>=0 and z.max()<=1.000001 for z in (a,b))
    if source=='resize_pool':
        assert digest(p/'report.json')=='a3c85c880530d714573d57089c9da640a35adcd2519ee2eab2933d79f186370e'
        anchors={'coarse':[0]*2048}
        primary='coarse'
        pool=plan['groups']
    else:
        anchors=plan['anchors']
        primary='geometry'
        pool=plan['pool']
    result={}
    for k,g in anchors.items():
        if source=='resize_pool':
            choices=[[x['old_rank'],x['new_rank']] for x in rows]
            ref=[r['means'][s] for s in ('rank_only','fit_rank')]
        else:
            choices=[x['choices'][k] if x['choices'] else [g[j]]*2 for j,x in enumerate(rows)]
            ref=r['results'][k]['all']['means'][2:]
        v=compare(pool,np.asarray(g),*np.array(choices).T,a,b)
        assert np.allclose([v['rank_only'],v['fit_then_rank']],ref,atol=1e-10,rtol=0)
        result[k]=v
    d=result[primary]['change_order']
    dest=OUT/source
    dest.mkdir(exist_ok=True)
    pin(dest/'report.json',dict(status='completed',n=r['n'],primary=primary,protocol=digest(OUT/'protocol.json'),
        source=digest(p/'report.json'),results=result,passed=bool(r['odd']==0 and d['delta']>=.003 and d['ci95'][0]>0)))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    OUT.mkdir(exist_ok=True)
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),sources=PROTOS,
        scope='Frozen training screens only. No change to any winner or official release gate. Prior 87 diagnostic, 89 geometry primary.',
        gate='Incremental gain for fit-before-pick >=.003, grouped lower95 positive, no odd rays in edited scores.'))
    for group in PROTOS:run(group)

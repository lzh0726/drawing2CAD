"""Train-only replay of the three frozen gallery winners at widths 3, 8 and 24."""
import fcntl, hashlib, os, time
from pathlib import Path

import numpy as np
import torch
from bench_manifest import digest, publish, read
from iter2_joint import pin
from iter9_selective import summary
from iter12_width import OUT as WIDE, START, COUNT, proxy
from iter32_grid import agreement
from iter66_voted import predict, predictors, s
from iter89_held import inputs, PAIRS, NFIT

OUT=WIDE.parent/'wide_material'
SOURCE='03d0b0440b7a3d7d7e4ca003619964bef93214f88b6d853803a5475fa8c250fa'
SEAL='f0971a4651a3920ff2fda6d7aeb14222b376dbeb6376790d82230c70c8fd7aa6'
WIDTHS=(3,8,24)
MARGIN=.002


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,at=time.time(),pid=os.getpid(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def sources():
    assert digest(WIDE/'report.json')==SOURCE and digest(WIDE/'sealed.json')==SEAL
    w=read(WIDE/'sealed.json')
    assert digest(WIDE/'protocol.json')==w['protocol']
    cfg=read(WIDE/'protocol.json')
    assert all(digest(Path(k))==h for k,h in cfg['scripts'].items())
    assert cfg['data']==digest(PAIRS/'report.json')
    items,pool,anchors=inputs()
    held=np.array(pool)[:,0]
    q,ids=np.array(w['targets']),np.array(w['ids'])
    assert START==160 and COUNT==1840 and np.array_equal(q,held[START:])
    assert ids.shape==(COUNT,24) and np.array_equal(ids[:,:3],np.array(pool)[START:,1:])
    assert ids.min()>=0 and ids.max()<len(items) and not np.isin(ids,held).any()
    assert all(len(set(row))==24 for row in ids)
    pos=np.array([w['winners'][str(k)] for k in WIDTHS]).T
    assert pos.shape==(COUNT,3) and ((pos>=0)&(pos<np.array(WIDTHS))).all()
    assert (pos[:,0]==anchors['geometry'][START:]).all()
    assert ((pos[:,1:]==pos[:,:-1])|(pos[:,1:]>=np.array(WIDTHS[:-1]))).all()
    peers=np.take_along_axis(ids,pos,1)
    assert digest(s.NEW)==read(s.D/'report.json')['grid']['grid']
    grid=np.load(s.NEW,mmap_mode='r',allow_pickle=False)
    present=grid.reshape(len(grid),-1).any(1)
    assert not present[held].any()
    photos=s.features()
    keys=[hashlib.sha256(v.tobytes()).digest() for v in photos]
    split=read(s.LEARN/'split.json')
    gallery=set(split['train']+split['check'])|set(ids.flat)
    assert set(held).isdisjoint(gallery)
    assert {keys[j] for j in q}.isdisjoint(keys[j] for j in gallery)
    return q,peers,np.array(anchors['volume'][START:]),photos,grid,present[peers]


def choose(scores,valid):
    # Each forecast must support the same challenger against the width-3 incumbent.
    assert scores.shape==(len(valid),3,2) and np.isfinite(scores).all()
    gains=(scores-scores[:,:1]).min(2)
    eligible=valid[:,:1]&valid&(gains>MARGIN)
    return np.where(eligible,gains,0.).argmax(1)


def blind(q,peers,photos,grid,valid):
    models=predictors()
    score=np.empty((2,COUNT,3,2))
    for start in range(0,COUNT,12):
        block=np.arange(start,min(start+12,COUNT))
        forecasts=predict(models,photos[q[block]])
        # Control: the preceding query's forecasts, same candidate triples and eligibility.
        for j in range(2):
            target=(block+j)%COUNT
            refs=grid[peers[target]].astype(float)/255
            score[j,target]=np.stack([agreement(p,refs) for p in forecasts],axis=2)
        if start%120==0:state('forecast',start+len(block))
    picks=[choose(a,valid).tolist() for a in score]
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),targets=q.tolist(),
        winners=peers.tolist(),valid=valid.tolist(),scores=score.tolist(),choices=picks))


def assess(q,peers,volume,valid):
    a=read(OUT/'sealed.json')
    assert a['protocol']==digest(OUT/'protocol.json') and a['targets']==q.tolist()
    assert a['winners']==peers.tolist() and a['valid']==valid.tolist()
    picks=np.array([choose(z,valid) for z in np.array(a['scores'])])
    assert picks.shape==(2,COUNT) and picks.tolist()==a['choices']
    assert digest(WIDE/'report.json')==SOURCE and digest(WIDE/'sealed.json')==SEAL
    old=read(WIDE/'report.json')
    assert old['seal']==SEAL and old['pairs']==digest(WIDE/'paired.json')
    pairs=np.array(read(WIDE/'paired.json'))
    assert pairs.shape==(COUNT,3,2) and np.isfinite(pairs).all()
    assert digest(PAIRS/'labels.json')==read(PAIRS/'report.json')['labels']
    original=read(PAIRS/'labels.json')[NFIT+START:]
    assert [v['i'] for v in original]==q.tolist()
    labels=np.array([v['scores'] for v in original])
    rows=np.arange(COUNT)
    first=np.array(read(WIDE/'sealed.json')['winners']['3'])
    assert np.array_equal(labels[rows,first],pairs[:,0])
    for j in (1,2):
        same=peers[:,j]==peers[:,j-1]
        assert np.array_equal(pairs[same,j],pairs[same,j-1])
    clean=pairs[:,:,1].max(1)<=.005*proxy.N**2
    y=pairs[:,:,0]
    primary,control=y[rows,picks]
    def compare(mask,key):
        b=y[mask,0]
        for j,k in enumerate(('k8','k24'),1):
            assert summary(b,y[mask,j])==old[key][k]
        v=primary[mask]
        main=summary(b,v)
        contrast=summary(control[mask],v)
        strong=summary(labels[rows,volume,0][mask],v)
        eligible=valid[:,0]&(valid[:,1:]&(peers[:,1:]!=peers[:,:1])).any(1)
        return dict(eligible=int(eligible[mask].sum()),chosen=np.bincount(picks[0,mask],minlength=3).tolist(),
            shifted_chosen=np.bincount(picks[1,mask],minlength=3).tolist(),
            over_k3=main,over_shifted=contrast,over_volume=strong,upper=float(y[mask].max(1).mean()),
            passed=main['delta']>=.010 and min(r['ci95'][0] for r in (main,contrast,strong))>0)
    total=compare(np.ones(COUNT,bool),'all')
    filtered=compare(clean,'consistent_rays')
    pin(OUT/'report.json',dict(status='completed',n=COUNT,all=total,clean=filtered,
        passed=total['passed'] and filtered['passed'],seal=digest(OUT/'sealed.json'),
        protocol=a['protocol'],metric=old['metric']))


def run():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    state('verify')
    q,peers,volume,photos,grid,valid=sources()
    pin(OUT/'protocol.json',dict(source=SOURCE,seal=SEAL,seed=42,margin=MARGIN,widths=WIDTHS,
        scripts={k:digest(Path(k+'.py')) for k in ('iter103_wide','iter89_held','iter66_voted','iter32_grid',
            'iter32_net','iter32_lift','iter41_half','iter9_selective')},
        weights=[digest(d/'network.pt') for d in (s.LEARN,s.MODEL)],calibration=digest(s.CAL/'table.json'),
        grid=digest(s.NEW),split=digest(s.LEARN/'split.json'),labels=digest(PAIRS/'report.json'),
        scope='Train-only 1840 previously used queries. No new CAD, no claim of independent confirmation.',
        rule='Missing K3 grid keeps K3. Skip missing challengers. Maximize smaller of two material overlap gains, both strictly >.002. Prefer narrower tie. Control rolls predictions by one query.',
        gate='All and original stable-ray subset: gain >=.010 over K3, positive paired 95% lower bounds vs K3, shifted and volume. No automatic release.'))
    if not (OUT/'sealed.json').exists():blind(q,peers,photos,grid,valid)
    state('score',COUNT)
    assess(q,peers,volume,valid)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(15)
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                state('completed',COUNT)
            except Exception:
                state('attention_required')
                raise

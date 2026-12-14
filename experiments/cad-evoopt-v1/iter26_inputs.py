"""Reuse round 19 training queries and features. Store no evaluation labels."""
import os,fcntl,time
from pathlib import Path
import numpy as np
from bench_manifest import read,digest,publish
from iter2_joint import pin
import iter19_rank as prior

OUT=prior.I/'tree_train'
CACHE=Path('/data/lzh/cache/cad_evoopt_v1/trees26_inputs.npz')
REFERENCE='80d1d18e7f6cf7204c0818bcbf3e5835c6e27f280d00c495d4368ef6be408afd'


def state(phase):
    publish(OUT/'features_state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def check():
    prev=prior.OUT
    assert digest(prev/'report.json')==REFERENCE
    r=read(prev/'report.json')
    assert digest(prev/'sealed.json')==r['seal'] and digest(prev/'protocol.json')==r['protocol']
    plan=read(prev/'protocol.json')
    assert plan['pairs']==digest(prior.PAIRS/'report.json')
    assert all(digest(Path(n+'.py'))==s for n,s in plan['scripts'].items())
    return read(prev/'sealed.json')


def run():
    old=check()
    original=prior.state
    try:
        prior.state=state
        x,y,h,queries,previous=prior.features()
    finally:
        prior.state=original
    assert previous==old['choices']['kernel'] and queries==old['queries']
    assert x.shape[:2]==(7985,3) and y.shape==(7985,3) and h.shape==(2000,3,x.shape[2])
    assert all(np.isfinite(z).all() for z in [x,y,h])
    state('replay')
    m=prior.rank.base.fit(x,y)
    assert prior.rank.base.predict(h,m).argmax(1).tolist()==old['choices']['squared']
    if not CACHE.exists():
        tmp=CACHE.with_suffix('.part')
        with tmp.open('wb') as f:np.savez(f,x=x,y=y,h=h)
        tmp.replace(CACHE)
    with np.load(CACHE,allow_pickle=False) as a:
        assert all(np.array_equal(a[k],v) for k,v in dict(x=x,y=y,h=h).items())
    pin(OUT/'inputs.json',dict(cache=digest(CACHE),previous=REFERENCE,queries=queries,d=x.shape[2],
                               script=digest(Path(__file__)),status='completed'))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'features.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            state('verify')
            run()
            state('completed')
        except Exception:
            state('attention_required')
            raise

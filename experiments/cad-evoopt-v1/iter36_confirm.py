"""Re-run the unmodified round-32 screen and conditional CPU fit with verified repairs only."""
from pathlib import Path
import os,fcntl,time
import numpy as np
from bench_manifest import digest,read,publish
from iter2_joint import pin
import iter36_retry as retry
import iter32_screen as screen

I=retry.OUT.parent
OUT=I/'material_retest'
NEW=retry.GRIDS.parent/'material_grid_v2.npy'
LEARN=I/'learned_material_v2'


def state(phase):
    publish(OUT/'process.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    src=retry.ORIGINAL
    oldfit=I/'learned_material'
    assert digest(src/'protocol.json')=='6c3290ee9e116f23eb446945b282fb4409ae6ac927c09f6211a4999da58f2b01'
    assert digest(oldfit/'protocol.json')=='c47949a618b27e67639aa8eed152d3705c4fd3b588952d4c66bb92ac697cb293'
    for root in [src,oldfit,retry.OUT]:
        assert all(digest(Path(k))==v for k,v in read(root/'protocol.json')['files'].items())
    assert read(oldfit/'report.json')['stop']=='real_material_screen'
    assert read(oldfit/'report.json')['screen']==digest(src/'report.json')
    receipt=read(src/'report.json')
    assert receipt['protocol']==digest(src/'protocol.json') and receipt['measured']==7575 and not receipt['passed']
    pin(OUT/'lineage.json',dict(retry=digest(retry.OUT/'protocol.json'),original=digest(src/'report.json'),
         fit=digest(oldfit/'protocol.json'),script=digest(Path(__file__)),change='Retry previously empty training grids only. Identical population, thresholds, screen and fit. Never alter source grids.'))
    state('await_retry')
    with (retry.OUT/'lock').open('r') as f:fcntl.flock(f,fcntl.LOCK_SH)
    r=read(retry.OUT/'report.json')
    assert r['protocol']==digest(retry.OUT/'protocol.json') and r['status']=='completed'
    if not r['passed']:
        state('retry_rejected')
        return
    assert digest(retry.GRIDS)==receipt['grid']['grid'] and digest(retry.RECOVERED)==r['cache']
    assert r['old']==7575 and r['new']>=7586 and r['n']==7985
    state('combine')
    _,train,held=screen.population()
    with np.load(retry.RECOVERED,allow_pickle=False) as z:
        idx,g=z['idx'],z['grid']
    assert len(idx)==sum(r['recovered'].values())==len(set(idx)) and np.isin(idx,train).all()
    assert g.dtype==np.uint8 and g.shape==(len(idx),32,32,32) and g.reshape(len(idx),-1).any(1).all()
    base=np.load(retry.GRIDS,allow_pickle=False)
    assert not base[idx].any() and not base[held].any()
    base[idx]=g
    if not NEW.exists():
        temp=NEW.with_suffix('.pending')
        with temp.open('xb') as file:np.save(file,base,allow_pickle=False)
        temp.replace(NEW)
    merged=np.load(NEW,mmap_mode='r',allow_pickle=False)
    assert np.array_equal(merged,base)
    del base,merged
    pin(OUT/'registered.json',dict(grid=digest(NEW),accepted=receipt['grid']['accepted']+len(idx),
        mesh_count=receipt['grid']['mesh_count'],lineage=digest(OUT/'lineage.json'),recovery=digest(retry.OUT/'report.json')))
    # These paths are confined to this Python process. Both old entrypoints and their output stay intact.
    screen.OUT,screen.GRIDS=OUT,NEW
    if not (OUT/'report.json').exists():
        state('screen')
        screen.run()
    new=read(OUT/'report.json')
    assert new['protocol']==digest(OUT/'protocol.json')==receipt['protocol']
    assert new['grid']==read(OUT/'registered.json') and new['measured']==r['new']
    assert new['diagnostic']['old']==receipt['diagnostic']['old']
    screen.state('completed',new['n'])
    if not new['passed']:
        state('screen_rejected')
        return
    import iter32_fit as fit
    fit.OUT,fit.SCREEN,fit.GRIDS=LEARN,OUT,NEW
    assert fit.protocol()==read(oldfit/'protocol.json')
    LEARN.mkdir(parents=True,exist_ok=True)
    with (LEARN/'lock').open('a') as h:
        fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state('fit')
        if not (LEARN/'report.json').exists():
            fit.run()
        trained=read(LEARN/'report.json')
        assert trained['screen']==digest(OUT/'report.json') and trained['status']=='completed'
        assert trained['protocol']==digest(LEARN/'protocol.json')==digest(oldfit/'protocol.json')
        fit.state('completed')
    state('completed')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'runner.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:run()
        except Exception:
            state('attention_required')
            raise

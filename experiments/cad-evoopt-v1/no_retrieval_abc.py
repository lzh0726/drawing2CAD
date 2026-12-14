"""Blind generation on anonymous 128. Never loads STEP, reference metadata or a solution bank."""
import fcntl
import os
import sys
import subprocess
from pathlib import Path

from bench_manifest import RUN,digest,read,lines
import run_final500 as driver

ROOT=RUN/'no_retrieval/fresh128_v1'
SPLIT=ROOT/'split'
OUT=ROOT/'base'
IMAGES=SPLIT/'images.jsonl'
driver.F=OUT
driver.ENGINE=OUT/'service.json'
driver.SCRIPT=Path(__file__).resolve()


def check():
    driver.check_source()
    report=read(SPLIT/'report.json')
    assert report['n']==128 and report['status']=='passed' and not any(report['overlaps'].values())
    assert digest(SPLIT/'protocol.json')==report['protocol'] and digest(IMAGES)==report['images']
    assert digest(SPLIT/'view_hashes.json')==report['view_hashes']
    images=lines(IMAGES)
    hashes=read(SPLIT/'view_hashes.json')
    assert len(images)==len(hashes)==128 and {r['id'] for r in images}==set(hashes)
    root=Path('/data/lzh/cache/cad_evoopt_v1/no_retrieval/fresh128_v1/inputs')
    for row in images:
        assert set(row)=={'id','images'} and len(row['images'])==8
        i=row['id']
        assert len(i)==24 and int(i,16)>=0
        assert all(Path(p).resolve()==root/i/f'{i}_{j}.png' for j,p in enumerate(row['images']))
        assert [digest(Path(p)) for p in row['images']]==hashes[i]
    pre=dict(read(RUN/'bench/base/blind_protocol.json'),manifest=report['images'])
    assert pre['weights']==digest(driver.JUDGE) and pre['model']==driver.MODEL
    assert pre['search']==digest(Path('evo_search.py')) and read(driver.JUDGE)['gate_passed']
    assert driver.F==OUT and driver.ENGINE.parent==OUT
    return set(hashes),pre


def sealed(s,ids,protocol):
    file=OUT/s/'sealed.json'
    if not file.exists():return False
    rec=read(file)
    assert rec['model']==driver.MODEL and read(OUT/'blind_protocol.json')==protocol
    assert rec['stage']==s and len(rec['rows'])==128 and {r['id'] for r in rec['rows']}==ids
    return True


def main():
    from iter2_joint import pin
    driver.state('preflight')
    ids,protocol=check()
    pin(OUT/'policy.json',dict(n=128,split=digest(SPLIT/'report.json'),blind=protocol,topology='A_mtp',
        stages=['A','B0','B','C'],model=driver.MODEL,lora=False,retrieval=False,
        design='Fixed IDs and all denominators. B0 reuses same k0 raw requests. A+B+C unchanged. Score only after final no-bank method is locked.',
        scripts={n:digest(Path(n)) for n in ('run_final500.py','service.py','no_retrieval_abc.py','evo_search.py','evo_geometry.py')}))
    for stage in ('A','B0','B','C'):
        if stage=='C' and driver.owned():
            driver.state('release_vllm')
            driver.execute(driver.SCRIPT,'stop',system=True)
        if sealed(stage,ids,protocol):continue
        for attempt in (1,2):
            pid=driver.ready() if stage!='C' else None
            assert check()==(ids,protocol)
            driver.state(stage,service_pid=pid,attempt=attempt)
            try:
                driver.execute('evo_search.py','--stage',stage,'--manifest',IMAGES,'--run',OUT,
                    '--model',driver.MODEL,'--weights',driver.JUDGE)
                break
            except subprocess.CalledProcessError:
                if attempt==2:raise
        assert sealed(stage,ids,protocol)
    assert not driver.owned()
    pin(OUT/'report.json',dict(n=128,model=driver.MODEL,policy=digest(OUT/'policy.json'),
         sealed={s:digest(OUT/s/'sealed.json') for s in ('A','B0','B','C')},status='complete'))
    driver.state('sealed','completed',report=digest(OUT/'report.json'))


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    if len(sys.argv)>1:
        assert sys.argv[1:] in (['base'],['stop'])
        driver.service.RUN=OUT
        driver.service.main()
    else:
        OUT.mkdir(parents=True,exist_ok=True)
        with (OUT/'driver.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:main()
            except Exception as exc:
                driver.state(read(OUT/'state.json')['stage'],'attention_required',error_type=type(exc).__name__)
                raise

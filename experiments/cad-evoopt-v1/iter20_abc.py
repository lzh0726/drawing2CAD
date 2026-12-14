"""One isolated 512-image-group A/B/C run. Reuse the production service and readiness checks."""
import fcntl,os,sys,subprocess
from pathlib import Path
import run_final500 as driver
from bench_manifest import RUN,digest,lines,read

ROOT=RUN/'iteration2/confirm512'
DATA=ROOT/'data'
OUT=ROOT/'predict'
MANIFEST=DATA/'images.jsonl'
PROTOCOL='a2c47936bb4714d9bdcc4c578e3c8ddda8dd36b6e18414744752ac321e53868f'
driver.F=OUT
driver.ENGINE=OUT/'service.json'
driver.SCRIPT=Path(__file__).resolve()


def check():
    driver.check_source()
    a=read(DATA/'report.json')
    assert a['status']=='passed' and a['n']==512 and not any(a['overlaps'].values())
    assert digest(ROOT/'protocol.json')==a['protocol']==PROTOCOL
    assert all(digest(Path(name))==v for name,v in read(ROOT/'protocol.json')['implementation'].items())
    assert a['images']==digest(MANIFEST) and a['assets']==digest(DATA/'view_hashes.json')
    expected=read(DATA/'view_hashes.json')
    rows=lines(MANIFEST)
    assert len(rows)==len(expected)==512 and {r['id'] for r in rows}==expected.keys()
    folder=Path('/data/lzh/cache/cad_evoopt_v1/confirm512')
    for r in rows:
        assert set(r)=={'id','images'} and len(set(r['images']))==8
        assert all(Path(p).resolve().is_relative_to(folder) for p in r['images'])
        assert [digest(Path(p)) for p in r['images']]==expected[r['id']]
    protocol=dict(read(RUN/'bench/base/blind_protocol.json'),manifest=a['images'])
    assert protocol['weights']==digest(driver.JUDGE) and protocol['model']==driver.MODEL
    assert protocol['search']==digest(Path('evo_search.py')) and read(driver.JUDGE)['gate_passed']
    assert driver.F==OUT and driver.ENGINE.parent==OUT and driver.SCRIPT==Path(__file__).resolve()
    return set(expected),protocol


def sealed(stage,ids,protocol):
    path=OUT/stage/'sealed.json'
    if not path.exists():return False
    data=read(path)
    assert read(OUT/'blind_protocol.json')==protocol and data['model']==driver.MODEL
    assert data['stage']==stage and len(data['rows'])==512 and {r['id'] for r in data['rows']}==ids
    return True


def main():
    from iter2_joint import pin
    driver.state('preflight')
    ids,protocol=check()
    pin(OUT/'policy.json',dict(protocol=PROTOCOL,blind=protocol,model=driver.MODEL,lora=False,topology='A_mtp',
        scripts={n:digest(Path(n)) for n in ['iter20_abc.py','run_final500.py','service.py']},n=512))
    for stage in 'ABC':
        if stage=='C' and driver.owned():
            driver.state('release_vllm')
            driver.execute(driver.SCRIPT,'stop',system=True)
        if sealed(stage,ids,protocol):continue
        for attempt in (1,2):
            engine=driver.ready() if stage!='C' else None
            assert check()==(ids,protocol)
            driver.state(stage,service_pid=engine,attempt=attempt)
            try:
                driver.execute('evo_search.py','--stage',stage,'--manifest',MANIFEST,
                               '--run',OUT,'--model',driver.MODEL,'--weights',driver.JUDGE)
                break
            except subprocess.CalledProcessError:
                if attempt==2:raise
        assert sealed(stage,ids,protocol)
    assert not driver.owned()
    pin(OUT/'report.json',dict(n=512,model=driver.MODEL,policy=digest(OUT/'policy.json'),
        sealed={s:digest(OUT/s/'sealed.json') for s in 'ABC'},status='completed'))
    driver.state('sealed','completed',report=digest(OUT/'report.json'))


if __name__=='__main__':
    os.umask(0o077)
    if len(sys.argv)>1:
        if sys.argv[1:] not in (['base'],['stop']):raise SystemExit(2)
        driver.service.RUN=OUT
        driver.service.main()
    else:
        OUT.mkdir(parents=True,exist_ok=True)
        with (OUT/'driver.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:main()
            except Exception as exc:
                driver.state(read(OUT/'state.json')['stage'],'attention_required',error_type=type(exc).__name__)
                raise

"""One-shot CPU continuation of the three existing confirm512 jobs, no test-set entrypoint."""
import fcntl,os,subprocess,sys,time
from pathlib import Path
from bench_manifest import digest,publish,read
from iter20_abc import ROOT,PROTOCOL
from iter2_joint import pin

OUT=ROOT/'finish'
SOURCES={'neighbors':'iter20_neighbors.py','geometry':'iter20_geometry.py','predict':'iter20_abc.py'}
SCRIPTS=list(SOURCES.values())+['iter20_select.py','iter20_score.py','iter20_finish.py']


def state(phase,**details):
    publish(OUT/'state.json',dict(pid=os.getpid(),phase=phase,at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**details))


def pending(job,identity):
    folder=ROOT/job
    s=read(folder/'state.json')
    status=s.get('status') if job=='predict' else s['phase']
    if status=='completed':
        r=read(folder/'report.json')
        assert r['status']=='completed' and r['n']==512
        return False
    assert status!='attention_required' and [s['pid'],s['start_ticks']]==identity
    proc=Path('/proc')/str(s['pid'])
    stat=(proc/'stat').read_text().rsplit(')',1)[1].split()
    assert stat[0] not in ('Z','X') and stat[19]==s['start_ticks']
    assert (proc/'cwd').resolve()==Path.cwd()
    assert SOURCES[job].encode() in (proc/'cmdline').read_bytes().split(b'\0')
    return True


def run():
    assert digest(ROOT/'protocol.json')==PROTOCOL and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    ids={}
    for name in SOURCES:
        q=read(ROOT/name/'state.json')
        ids[name]=[q['pid'],q['start_ticks']]
    plan=dict(protocol=PROTOCOL,processes=ids,scripts={p:digest(Path(p)) for p in SCRIPTS})
    pin(OUT/('inputs_'+str(os.getpid())+'.json'),plan)
    while True:
        wait=[j for j,i in ids.items() if pending(j,i)]
        if not wait:break
        state('upstream',pending=wait,processes=ids)
        time.sleep(20)
    for stage in ('select','score'):
        state(stage)
        assert all(digest(Path(name))==v for name,v in plan['scripts'].items())
        subprocess.run([sys.executable,'-Bu','iter20_'+stage+'.py'],check=True,stdin=subprocess.DEVNULL)
        folder=ROOT/stage
        r=read(folder/'report.json')
        assert r['status']=='completed' and r['n']==512 and r['protocol']==digest(folder/'protocol.json')
        if stage=='select':
            assert digest(folder/'sealed.json')==r['seal']
        else:
            assert r['seal']==digest(ROOT/'select/sealed.json') and r['pairs']==digest(folder/'paired.json')
            assert r['pooled']['n']==572 and r['passed']==(r['fresh_passed'] and r['pooled']['passed'])
    state('completed',qualified=r['passed'],summary=digest(ROOT/'score/report.json'))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    os.umask(0o077)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            state('verify')
            run()
        except Exception as exc:
            state('attention_required',at_stage=read(OUT/'state.json')['phase'],error=type(exc).__name__)
            raise

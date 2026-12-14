"""One-shot dependency on the training-library screen, no polling or test evaluation."""
import fcntl,os,subprocess,sys,time
from pathlib import Path
from bench_manifest import RUN,read,digest,publish

I=RUN/'iteration2'
SCREEN=I/'mass_profile_screen'
TRAIN=I/'mass_profile_train'
CHECK=I/'mass_profile_transfer'


def state(phase):
    publish(TRAIN/'handoff.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def run():
    scripts={k:digest(Path('iter17_'+k+'.py')) for k in ('pose','rank','transfer')}
    def stage(k):
        state(k)
        f='iter17_'+k+'.py'
        assert scripts[k]==digest(Path(f))
        subprocess.run([sys.executable,'-B',f],check=True)
    state('await_screen')
    with (SCREEN/'lock').open('r') as f:
        fcntl.flock(f,fcntl.LOCK_SH)
        assert read(SCREEN/'state.json')['phase']=='completed'
        report=read(SCREEN/'report.json')
        assert report['protocol']==digest(SCREEN/'protocol.json')
    stage('pose')
    if not report['passed']:return 'gate_not_met'
    stage('rank')
    if not read(TRAIN/'report.json')['passed']:return 'internal_gate_not_met'
    stage('transfer')
    for group in ['mine','dev']:
        if not read(CHECK/group/'report.json')['passed']:return 'geometry_not_confirmed'
    return 'completed'


if __name__=='__main__':
    os.umask(0o077)
    TRAIN.mkdir(parents=True,exist_ok=True)
    with (TRAIN/'handoff.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:state(run())
        except Exception:
            state('attention_required')
            raise

"""One-shot handoff on completion of the two already launched data jobs. No polling."""
from pathlib import Path
import fcntl
import os
import subprocess
import sys
import time
from bench_manifest import RUN, digest, read, publish

ROOT=RUN/'iteration2'
OUT=ROOT/'interval_ranking'


def state(phase,**metadata):
    publish(OUT/'handoff.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
            start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**metadata))


def wait_for(job):
    state('await_'+job)
    with (ROOT/job/'lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH)
        if read(ROOT/job/'state.json')['phase']!='completed' or not (ROOT/job/'report.json').is_file():
            raise RuntimeError('Predecessor incomplete')


def run():
    scripts={k:digest(Path(k)) for k in ['iter5_rank.py','iter5_pairs.py','iter5_mine.py']}
    wait_for('interval_pairs')
    assert all(digest(Path(k))==v for k,v in scripts.items())
    state('rank')
    subprocess.run([sys.executable,'-B','iter5_rank.py'],check=True)
    if not read(OUT/'report.json')['advance']:
        state('internal_gate_not_met')
        return
    wait_for('spatial_mine200')
    assert all(digest(Path(k))==v for k,v in scripts.items())
    state('mine')
    subprocess.run([sys.executable,'-B','iter5_mine.py'],check=True)
    report=ROOT/'interval_rank_mine/report.json'
    state('completed',evaluated=read(report)['n'],receipt=digest(report))


if __name__=='__main__':
    os.umask(0o077)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'handoff.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:run()
        except Exception as exc:
            state('attention_required',reason=type(exc).__name__)
            raise

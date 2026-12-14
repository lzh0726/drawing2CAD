"""Rejoin the completed screen to the unstarted fit with the usual reader lock."""
import os,fcntl
from pathlib import Path
import iter36_confirm as job
from bench_manifest import read,digest


def alive(state):
    path=Path('/proc')/str(state['pid'])/'stat'
    if not path.exists():return False
    fields=path.read_text().rsplit(')',1)[1].split()
    return fields[0] not in ('Z','X') and fields[19]==state['start_ticks']


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(12)
    d,u=job.OUT,job.LEARN
    with (d/'runner.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        before=read(d/'process.json')
        waiting=read(u/'state.json')
        assert before['phase']=='attention_required' and waiting['phase']=='await_screen'
        assert not alive(before) and not alive(waiting)
        assert not any((u/f).exists() for f in ('fit.json','network.pt','split.json','report.json'))
        assert (d/'state.json').is_file() and read(d/'state.json')['phase']=='completed'
        assert read(d/'report.json')['passed'] and not (d/'lock').exists()
        assert digest(Path('iter36_confirm.py'))==read(d/'lineage.json')['script']
        # The original screen.run() caller held runner.lock instead of screen.lock.
        # Initialize the agreed lock after checking the original writer has finished.
        with (d/'lock').open('x') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            job.pin(d/'handoff.json',dict(before=before,waiting=waiting,screen=digest(d/'report.json'),
                protocol=digest(u/'protocol.json'),script=digest(Path(__file__))))
        try:job.run()
        except Exception:
            job.state('attention_required')
            raise

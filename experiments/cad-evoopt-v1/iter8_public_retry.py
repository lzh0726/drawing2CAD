"""Complete the existing public split audit once, only after a confirmed missing HTTP shard."""
import fcntl, os
from pathlib import Path
from bench_manifest import read, publish, digest
from iter4_public_union import FOLDER as D, check
from iter2_joint import pin


def state(phase):
    publish(D/'retry.json',dict(phase=phase,pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def run():
    old=read(D/'state.json')['pid']
    p=Path('/proc')/str(old)
    with (D/'retry.lock').open('a') as slot:
        fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (D/'report.json').exists():return
        if p.exists():
            assert b'iter4_public_union.py' in (p/'cmdline').read_bytes().split(b'\0')
            state('await_release')
        with (D/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if (D/'report.json').is_file():
                state('no_retry_needed')
                return
            status=read(D/'state.json')
            fail=read(D/'failure.json')
            assert old==status['pid']==fail['pid'] and fail['reason']=='RuntimeError'
            assert status['phase']=='train' and status['checked']==status['shards']==2193
            assert set(status['failures'])=={'ReadTimeout'} and 0<status['failures']['ReadTimeout']<4
            pin(D/'timeout_before_retry.json',dict(state=status,failure=fail,script=digest(Path(__file__))))
            state('retry_missing')
            check()
            assert read(D/'report.json')['train']['n']==979633
            state('completed')


if __name__=='__main__':
    os.umask(0o077)
    try:run()
    except Exception:
        state('attention_required')
        raise

"""One isolated, restartable frozen-base ABC run. Release only our own vLLM after B."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from bench_manifest import RUN, digest, lines, publish, read
import service

F = RUN / 'final500_abc'
MODEL = 'qwen4-35b'
ENGINE = F / 'service.json'
JUDGE = RUN / 'stage0_judge_release.json'
SCRIPT = Path(__file__).resolve()
PID = os.getpid()
TICKS = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]
sim = service.existing


def state(stage, status='running', **details):
    publish(F / 'state.json', dict(pid=PID, start_ticks=TICKS, stage=stage, status=status,
                                  time=time.time(), model=MODEL, lora=False, **details))


def execute(*args, system=False):
    exe = '/usr/bin/python3' if system else sys.executable
    subprocess.run([exe, '-Bu', *map(str, args)], check=True, stdin=subprocess.DEVNULL)


def owned():
    if not ENGINE.exists():
        return False
    rec = read(ENGINE)
    if not sim.check_process(rec):
        return False
    expected = read(sim.bench.REPORT)['service_receipts'][0]['args']
    if (rec['args'] != expected or any('lora' in a.lower() for a in expected)
            or rec['topology'] != 'A_mtp' or Path(rec['log']).resolve().parent != F):
        raise RuntimeError('Unexpected live service')
    return True


def ready():
    while not owned() and not sim.bench.available():
        state('A_B', 'waiting_for_gpus', gpu=sim.bench.nvidia('index,utilization.gpu,memory.free'))
        time.sleep(30)
    state('vllm_start')
    execute(SCRIPT, 'base')
    names = {d['id'] for d in sim.bench.get('http://127.0.0.1:18080/v1/models')['data']}
    if not owned() or names != {MODEL}:
        raise RuntimeError('Expected only frozen base')
    return read(ENGINE)['pid']


def check_source():
    install = RUN / 'installation.json'
    if digest(install) != '01e11d5b3ae2c2e141ab032a4cceab97324db9c97ad62d5f6614badb78fd7b9a':
        raise RuntimeError('Installation inventory changed')
    if any(digest(Path(k)) != v for k, v in read(install)['sha256'].items()):
        raise RuntimeError('Production scripts changed')


def check_seal(stage, ids):
    path = F / stage / 'sealed.json'
    if not path.exists():
        return False
    seal = read(path)
    expected = dict(read(RUN / 'bench/base/blind_protocol.json'), manifest=digest(F/'images.jsonl'))
    if (read(F/'blind_protocol.json') != expected or seal['model'] != MODEL or seal['stage'] != stage
            or len(seal['rows']) != 500 or {r['id'] for r in seal['rows']} != ids):
        raise RuntimeError('Frozen protocol or IDs changed')
    return True


def main():
    state('preflight')
    check_source()
    execute('prepare_final500.py')
    ids = {r['id'] for r in lines(F / 'images.jsonl')}
    if len(ids) != 500:
        raise RuntimeError('Incomplete test population')
    for stage in 'ABC':
        if stage == 'C' and owned():
            state('release_vllm')
            execute(SCRIPT, 'stop', system=True)
        if check_seal(stage, ids):
            continue
        for attempt in (1, 2):
            engine_pid = ready() if stage in 'AB' else None
            check_source()
            state(stage, service_pid=engine_pid, attempt=attempt)
            try:
                execute('evo_search.py', '--stage', stage, '--manifest', F/'images.jsonl',
                        '--run', F, '--model', MODEL, '--weights', JUDGE)
                break
            except subprocess.CalledProcessError:
                if attempt == 2:
                    raise
                time.sleep(10)
        if not check_seal(stage, ids):
            raise RuntimeError('Missing stage seal')
    check_source()
    execute('prepare_final500.py')
    for attempt in (1, 2, 3):
        state('OCCT', attempt=attempt)
        try:
            execute('score_final500.py')
            break
        except subprocess.CalledProcessError:
            if attempt == 3:
                raise
            time.sleep(10)
    state('comparison')
    execute('compare_final500.py')
    result = read(F/'summary.json')
    if result['n'] != 500 or result['status'] != 'completed' or owned():
        raise RuntimeError('Incomplete comparison')
    state('comparison', 'completed', summary_sha256=digest(F/'summary.json'),
          reached_0p60=result['all']['abc']['reached_0p60'])


if __name__ == '__main__':
    os.umask(0o077)
    if len(sys.argv) > 1:
        if sys.argv[1:] not in (['base'], ['stop']):
            raise SystemExit(2)
        service.RUN = F
        service.main()
    else:
        with (F / 'driver.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                main()
            except Exception as exc:
                last = read(F/'state.json')
                state(last['stage'], 'attention_required', error_type=type(exc).__name__)
                raise

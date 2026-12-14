"""Measure bank80 development candidates in the OCCT sandbox, without references."""
from concurrent.futures import ThreadPoolExecutor
import math
import os

from bench_manifest import RUN, MAN, digest, lines, read
from iter2_joint import pin, sha
from score_stage import p1


DEV = RUN / 'iteration2/bank80/dev'
OUT = RUN / 'iteration2/fill_candidates'


def unavailable(key):
    return dict(fill=None, faces=None, dims=None, sha=key, ok=False)


def measure(item):
    key, code = item
    path = OUT / 'cache' / (key + '.json')
    if path.exists():
        hit = read(path)
        if hit['sha'] != key:
            raise ValueError('Wrong candidate cache key')
        return hit
    result = unavailable(key)
    try:
        response = p1.bridge.sandbox_run(dict(exec_render=True, code=code, render_views=False,
                                              cand_timeout=90), timeout=130)
        if response.get('ok') and response['report']['valid_single']:
            shape = response['report']
            dims = list(map(float, shape['dimensions']))
            faces = int(shape['faces'])
            if len(dims) == 3 and all(math.isfinite(x) and x > 0 for x in dims) and faces > 0:
                fill = float(shape['volume']) / math.prod(dims)
                if math.isfinite(fill) and fill > 0:
                    result = dict(fill=fill, faces=faces, dims=dims, sha=key, ok=True)
    except Exception as exc:
        print('Candidate unavailable', key[:12], type(exc).__name__, flush=True)
    pin(path, result)
    return result


def main():
    os.umask(0o077)
    os.nice(10)
    seal = digest(DEV / 'sealed.json')
    if seal != read(DEV / 'report.json')['seal']:
        raise ValueError('Unverified development seal')
    entries = read(DEV / 'sealed.json')
    dev = lines(MAN / 'image_dev.jsonl')
    ids = {r['id'] for r in dev}
    if len(entries) != 60 or len(dev) != 60 or len(ids) != 60 or {r['id'] for r in entries} != ids:
        raise ValueError('Expected all 60 development IDs')
    cases, tasks = {}, {}
    for row in entries:
        sid = row['id']
        src = DEV / 'blind' / (sid + '.json')
        if digest(src) != row['sha']:
            raise ValueError('Blind record changed')
        b = read(src)
        if b['id'] != sid or b['visual'].keys() != b['codes'].keys():
            raise ValueError('Candidate set changed')
        cases[sid] = {}
        for arm, code in b['codes'].items():
            key = sha(code)
            if key != b['visual'][arm]['sha']:
                raise ValueError('Candidate hash mismatch')
            ok = b['visual'][arm]['ok']
            cases[sid][arm] = (key, ok)
            if ok:
                tasks[key] = code
    pin(OUT / 'protocol.json', dict(seal=seal, dev=digest(MAN / 'image_dev.jsonl'),
                                    worker=digest(p1.LEGACY / 'cad_worker_a6000.py'),
                                    bridge=digest(p1.LEGACY / 'cad_worker_bridge.py')))
    with ThreadPoolExecutor(max_workers=8) as pool:
        measured = dict(zip(tasks, pool.map(measure, tasks.items())))
    result = {sid: {arm: measured[key] if ok else unavailable(key) for arm, (key, ok) in arms.items()}
              for sid, arms in cases.items()}
    pin(OUT / 'sealed.json', result)
    print('Dev cases', len(cases), 'unique programs', len(tasks),
          'measured', sum(m['ok'] for m in measured.values()), flush=True)


if __name__ == '__main__':
    main()

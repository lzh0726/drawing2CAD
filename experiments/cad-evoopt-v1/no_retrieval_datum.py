"""Dev60 CPU ablation. Lock the fork's choice, transfer only C's scale and datum."""
import fcntl
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import center_probe as cp
from bench_manifest import RUN, MAN, digest, lines, publish, read
from iter2_joint import pin, sha
from no_retrieval_fork import OUT as SOURCE, measure

OUT = RUN/'no_retrieval/dev_datum_v1'


def targets(base, selected):
    ratio = base['span']/selected['span']
    center = np.asarray(base['center'], float)
    size = np.asarray(base['dimensions'], float)
    scaled = np.asarray(selected['dimensions'], float)*ratio
    # Preserve C's origin when it lies exactly on a bounding plane or midplane.
    anchor = np.rint(2*center/size)*.5
    fixed = (abs(anchor) <= .5) & (abs(center/size-anchor) < 1e-5)
    return ratio, scaled, dict(span_only=np.asarray(selected['center'], float),
        center_span=center, anchor_span=np.where(fixed, scaled*anchor, center))


def reframe(item, ratio, dst):
    src = np.asarray(item['center'], float)
    if abs(ratio-1) < 1e-10 and np.allclose(src, dst, atol=1e-9, rtol=0):
        return item['code']
    return (item['code']+'\nimport cadquery as cq\n'
            'part = result.val() if isinstance(result, cq.Workplane) else result\n'
            f'result = part.translate({tuple((-src).tolist())!r}).scale({ratio!r})'
            f'.translate({tuple(dst.tolist())!r})')


def predict(bridge, row, source):
    base = source['pool']['C']
    key = source['arms']['guarded']
    selected = source['pool'][key]
    assert all(sha(x['code']) == x['sha'] for x in (base, selected))
    pool = {'C':base, key:selected}
    arms = dict(C='C', untreated=key)
    ratio, scaled, destinations = targets(base, selected)
    fallback = []
    seen = {v['code']:k for k,v in pool.items()}
    for name, dst in destinations.items():
        code = reframe(selected, ratio, dst)
        if code not in seen:
            m = measure(bridge, row, code, False)
            tol = 1e-5*max(scaled)
            if (m and np.allclose(m['center'], dst, atol=tol, rtol=0)
                    and np.allclose(m['dimensions'], scaled, atol=tol, rtol=0)
                    and np.isclose(m['fill'], selected['fill'], rtol=1e-5)
                    and np.isclose(m['span'], base['span'], rtol=1e-4)):
                pool[name] = m
                seen[code] = name
            else:
                seen[code] = None
        if seen[code] is None:
            fallback.append(name)
        arms[name] = seen[code] or key
    arms['guarded'] = arms['anchor_span']  # audit() uses this key for its primary gate.
    return dict(pool=pool, arms=arms, ratio=ratio, fallback=fallback)


def main():
    rows = lines(MAN/'image_dev.jsonl')
    seal = read(SOURCE/'sealed.json')
    assert len(rows) == len(seal['rows']) == 60 and set(seal['rows']) == {r['id'] for r in rows}
    assert seal['protocol'] == digest(SOURCE/'protocol.json')
    parent = read(SOURCE/'protocol.json')
    assert parent['dataset'] == 'Dev-Evolve 60' and parent['retrieval'] is False
    cp.OUT = OUT
    bridge = cp.sandbox()
    pin(OUT/'protocol.json', dict(dataset=parent['dataset'], retrieval=False,
        source=digest(SOURCE/'sealed.json'), manifest=digest(MAN/'image_dev.jsonl'),
        primary='guarded = anchor_span vs C', untreated='sealed fork guarded',
        scale='C max projected span / selected max projected span',
        runner={k:digest(Path(__file__).with_name(k)) for k in
                ('no_retrieval_datum.py','no_retrieval_fork.py','no_retrieval_audit.py','center_probe.py')},
        sandbox={p.name:digest(p) for p in (OUT/'sandbox').glob('*.py')}))
    protocol = digest(OUT/'protocol.json')

    def one(row):
        i = row['id']
        src = SOURCE/'blind'/(i+'.json')
        dst = OUT/'blind'/src.name
        assert digest(src) == seal['rows'][i]
        obj = read(src)
        assert obj['id'] == i and obj['protocol'] == seal['protocol']
        if not dst.exists():
            pin(dst, dict(id=i, protocol=protocol, **predict(bridge, row, obj)))
        saved = read(dst)
        assert saved['id'] == i and saved['protocol'] == protocol
        return i, digest(dst)

    hashes = {}
    with ThreadPoolExecutor(12) as workers:
        for i,h in workers.map(one, rows):
            hashes[i] = h
            publish(OUT/'progress.json', dict(phase='predict', n=len(hashes), pid=os.getpid()))
    pin(OUT/'sealed.json', dict(protocol=protocol, rows=hashes))
    publish(OUT/'progress.json', dict(phase='sealed', n=len(hashes)))
    subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--audit'], check=True)


if __name__ == '__main__':
    assert __debug__
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ['--audit']:
        from no_retrieval_audit import audit
        with (OUT/'audit.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            audit(OUT)
    else:
        assert len(sys.argv) == 1
        with (OUT/'predict.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            main()

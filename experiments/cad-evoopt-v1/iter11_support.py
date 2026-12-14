"""Training-only pilot: fit candidate aspect ratios to ordered silhouette supports."""
import os
import time
from pathlib import Path

import numpy as np
from bench_manifest import RUN, SIM, digest, lines, publish, read
from camera_symmetry import DIRS
from vista_judge import rgb

OUT = RUN / 'iteration2/support_train'
N, LIMIT = 160, 1.35
ANGLE = np.arange(32) * (np.pi / 16)
UV = np.column_stack((np.cos(ANGLE), np.sin(ANGLE)))


def directions():
    rays = []
    for d in DIRS:
        f = d / np.linalg.norm(d)
        right = np.cross([0, 0, 1], f)
        right /= np.linalg.norm(right)
        rays.extend(UV @ np.stack((right, -np.cross(f, right))))
    return np.array(rays)


RAYS = directions()


def support(paths):
    assert len(paths) == 8
    values = []
    for path in paths:
        img = np.asarray(rgb(path), dtype=np.float32)
        assert img.shape == (256, 256, 3)
        bg = img[np.r_[0:3, 253:256]][:, np.r_[0:3, 253:256]].mean((0, 1))
        y, x = np.where(np.sum((img - bg)**2, axis=2) > 1600)
        assert len(x)
        pixels = np.column_stack((x, y)) - 127.5
        values.extend((pixels @ UV.T).max(0))
    return np.array(values)


def relative(s):
    # A single unknown camera magnification multiplies all axes. Preserve volume.
    u = np.log(s)
    u -= u.mean()
    u *= np.log(LIMIT) / max(np.log(LIMIT), np.max(abs(u)))
    return np.exp(u).clip(1 / LIMIT, LIMIT)


def estimate(vertices, target):
    p = np.unique(vertices.reshape(-1, 3), axis=0)
    p = (p - (p.max(0) + p.min(0)) / 2) / np.ptp(p, axis=0).max()
    # Each support is locally linear in three scales at the maximizing vertex.
    def active(s):
        best = np.full(len(RAYS), -np.inf)
        indices = np.zeros(len(RAYS), dtype=int)
        for start in range(0, len(p), 4096):
            dots = (RAYS * s) @ p[start:start+4096].T
            local = dots.argmax(1)
            value = dots[np.arange(len(RAYS)), local]
            indices[value > best] = start + local[value > best]
            best = np.maximum(best, value)
        return p[indices] * RAYS
    first = active(np.ones(3)).sum(1)
    s = np.full(3, (first @ target) / (first @ first))
    for _ in range(12):
        a = active(s)
        w = np.sqrt(2 / np.maximum(2., abs(a @ s - target)))
        step = np.linalg.lstsq(w[:, None] * a, w * (target - a @ s), rcond=None)[0]
        s += np.clip(step, -.25 * s, .25 * s)
        if abs(step).max() < 1.e-6:
            break
    return relative(s)


def sanity():
    vertices = np.array([[x, y, z] for x in (0, 8) for y in (0, 5) for z in (0, 2)], float)
    expected = np.array([1.2, 1, 1/1.2])
    scaled = (vertices - [4, 2.5, 1]) * expected * 20
    target = (scaled @ RAYS.T).max(0)
    # For the first camera, u=(x+y)/sqrt(2), v=(x-y-2z)/sqrt(6).
    np.testing.assert_allclose(target[[0, 8]], [146/np.sqrt(2), (146+40/1.2)/np.sqrt(6)])
    np.testing.assert_allclose(estimate(vertices + [9, 3, -7], target), expected, atol=1.e-6)
    np.testing.assert_allclose(estimate(vertices, target / 2), expected, atol=1.e-6)
    check = relative([.001, 1, 100])
    assert check.min() >= 1/LIMIT and check.max() <= LIMIT and abs(check.prod()-1) < 1.e-9


def state(phase, n=0):
    publish(OUT/'state.json', dict(phase=phase, n=n, total=N, pid=os.getpid(), at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def run():
    from iter2_joint import pin
    from iter5_pairs import OUT as SRC, NFIT
    from iter5_voxel import POOL, meshes
    import iter5_interval as sim

    state('prepare')
    sanity()
    source = read(SRC/'report.json')
    assert read(sim.OUT/'report.json')['passed']
    assert source['neighbors'] == digest(SRC/'neighbors.json')
    assert source['protocol'] == digest(SRC/'protocol.json')
    assert read(SRC/'protocol.json')['source'] == digest(POOL)
    audit = read(SIM/'split_audit.json')
    assert audit['status'] == 'passed' and not any(audit['intersections'].values())
    assert digest(POOL) == read(SIM/'retrieval/reference_pool_audit.json')['pool20k_sha256']
    items = lines(POOL)
    table = np.array(read(SRC/'neighbors.json'))
    assert table.shape == (8192+2000, 4) and NFIT == 8192
    held = table[NFIT:, 0]
    assert len(set(held)) == 2000 and not np.isin(held, table[:NFIT]).any()
    assert not np.isin(held, table[:, 1:]).any()
    pairs = table[NFIT:NFIT+N, :2].tolist()
    scripts = {k:digest(Path(k)) for k in ('iter11_support.py','iter5_interval.py','iter5_voxel.py','camera_symmetry.py')}
    pin(OUT/'protocol.json', dict(scripts=scripts, parent=digest(SRC/'report.json'), pairs=pairs,
        views=8, directions=32, scale_limit=LIMIT, scale_rule='fixed box center; preserve volume',
        population='first 160 held training queries, first neighbor only, no filtering',
        metric='96-grid proxy maximum over original, centered, scaled and principal poses',
        control='unchanged', diagnostic='known target box ratios, post hoc only',
        gate='blind mean gain >= .015 with paired lower 95% > 0', seed=42, resamples=10000))
    state('candidates')
    candidates = dict(meshes(items, sorted({j for i,j in pairs})))
    sealed = OUT/'sealed.json'
    if not sealed.exists():
        chosen = []
        for n,(i,j) in enumerate(pairs, 1):
            v = sim.geom(candidates[j])[0][0]
            s = estimate(v, support(items[i]['images']))
            assert np.isfinite(s).all() and s.min() >= 1/LIMIT and s.max() <= LIMIT
            chosen.append(dict(query=i, neighbor=j, scale=s.tolist()))
            if n%10 == 0:
                state('fit', n)
        pin(sealed, dict(protocol=digest(OUT/'protocol.json'), choices=chosen))
    lock = read(sealed)
    assert lock['protocol'] == digest(OUT/'protocol.json')
    assert [[r['query'], r['neighbor']] for r in lock['choices']] == pairs
    # No query triangle, score, or ground-truth box was used to estimate a scale.
    state('score')
    assert source['labels'] == digest(SRC/'labels.json')
    prior = read(SRC/'labels.json')[NFIT:NFIT+N]
    targets = dict(meshes(items, [i for i,j in pairs]))
    rows = []
    for n,rec in enumerate(lock['choices']):
        i,j = pairs[n]
        target = sim.geom(targets[i])
        original = sim.geom(candidates[j])
        v = original[0][0]
        center = (v.min((0,1)) + v.max((0,1))) / 2
        oracle = relative(np.ptp(target[0][0], axis=(0,1)) / np.ptp(v, axis=(0,1)))
        def evaluate(s):
            a = original if s is None else sim.shape((v-center)*s + center)
            result = sim.poses(a, target)
            return [max(result['scores']), result['odd_max']]
        old = evaluate(None)
        assert prior[n]['i'] == i
        np.testing.assert_allclose(old, prior[n]['scores'][0], rtol=0, atol=1.e-8)
        rows.append([old, evaluate(rec['scale']), evaluate(oracle)])
        if (n+1)%10 == 0:
            state('score', n+1)
    pin(OUT/'paired.json', rows)
    data = np.array(rows)
    assert data.shape == (N,3,2) and np.isfinite(data).all()
    y = data[:,:,0]
    assert y.min() >= 0 and y.max() <= 1.000001
    draws = np.random.default_rng(42).integers(N, size=(10000,N))
    results = {}
    for k,arm in enumerate(['original','blind','known_box']):
        delta = y[:,k] - y[:,0]
        results[arm] = dict(mean=float(y[:,k].mean()), delta=float(delta.mean()),
            gain=int((delta>1.e-6).sum()), hurt=int((delta< -1.e-6).sum()),
            ci95=np.quantile(delta[draws].mean(1), [.025,.975]).tolist(),
            odd_above_limit=int((data[:,k,1] > .005 * sim.N**2).sum()))
    b = results['blind']
    pin(OUT/'report.json', dict(n=N, metric='training mesh proxy, not OCCT', methods=results,
        passed=b['delta']>=.015 and b['ci95'][0]>0, reference_scores_verified=N,
        protocol=digest(OUT/'protocol.json'), seal=digest(sealed), pairs=digest(OUT/'paired.json')))
    state('completed', N)


if __name__ == '__main__':
    import fcntl
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
            except Exception:
                state('attention_required')
                raise

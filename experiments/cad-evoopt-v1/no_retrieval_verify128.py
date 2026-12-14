"""Offline check of anonymized independent predictions, no model or CAD runtime required."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / 'reports/CAD-EvoOpt-20261213/no_retrieval'
SHA256 = '7b573693b9151467ef29af52f113931f87b3b656f4b4aeefa68a95174b594c7e'
NORM = 'iou_paper_normalized'
N = 128


def main():
    path = ROOT / 'fresh128_pairs.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA256, 'Unexpected CSV bytes'
    report = json.loads((ROOT / 'fresh128_v1_scored.json').read_bytes())
    assert report['n'] == N and report['retrieval'] is False
    data = {}
    with path.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            key = (row.pop('arm'), int(row.pop('case')))
            assert key not in data
            data[key] = {k: float(v) for k, v in row.items()}
            assert all(0 <= x <= 1 for x in data[key].values())
            assert all(data[key][k] in (0, 1) for k in ('valid_single', 'timeout'))
    arms = 'B0 A B C anchored p32 p64 high union'.split()
    assert set(data) == {(arm, j) for arm in arms for j in range(1, N+1)}
    boot = np.random.default_rng(42).integers(N, size=(10000, N))

    def values(arm, field=NORM):
        return np.array([data[arm, j][field] for j in range(1, N+1)])

    def ci(x):
        return np.quantile(x[boot].mean(1), [.025, .975])

    def check_pair(arm, base, ref):
        before = values(base)
        d = values(arm) - before
        np.testing.assert_allclose(d.mean(), ref['delta'], rtol=0, atol=1e-12)
        np.testing.assert_allclose(ci(d), ref['ci95'], rtol=0, atol=1e-12)
        assert (d > 1e-6).sum() == ref['wins']
        assert (d < -1e-6).sum() == ref['losses']
        assert ((before >= .78) & (d < -.08)).sum() == ref['high_hurt']

    print('arm            valid   timeout     raw     scale     norm')
    for arm in arms:
        ref = report['arms'][arm]
        for k in data[arm, 1]:
            actual = values(arm, k)
            if k == 'timeout':
                assert actual.sum() == ref['timeouts']
            else:
                np.testing.assert_allclose(actual.mean(), ref[k], rtol=0, atol=1e-12)
        assert (values(arm) >= .7).sum() == ref['count70']
        check_pair(arm, 'C', ref['vs_C'])
        print(f"{arm:12s} {values(arm,'valid_single').sum():7.0f} {values(arm,'timeout').sum():9.0f} "
              f"{values(arm,'iou_raw').mean():8.5f} {values(arm,'iou_scale_aligned').mean():8.5f} {values(arm).mean():8.5f}")
    check_pair('union', 'p32', report['secondary'])
    u = values('union')
    delta = u-values('C')
    print('union 95% CI', ci(u))
    print('union - C', round(delta.mean(), 8), 'paired 95% CI', ci(delta))
    print('Matched 128 parts x 9 arms. Fixed test500 is a separate evaluation.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O to keep integrity checks active.')
    main()

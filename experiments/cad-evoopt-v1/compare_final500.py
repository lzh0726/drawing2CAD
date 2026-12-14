"""Pair the sealed C evaluation with the pinned historical gen_014 results."""
import csv
import hashlib
import io
import math
import os
import re
from statistics import mean

import numpy as np
from bench_manifest import RUN, digest, lines, publish, read, write

F = RUN / 'final500_abc'
NORM = 'iou_paper_normalized'
IOU = ('iou_raw', 'iou_translation_aligned', 'iou_scale_aligned', NORM)
METRICS = ('valid_any', 'valid_single', *IOU)
COLUMNS = (*METRICS, 'prompt_tokens', 'generated_tokens', 'truncated', 'scoring_timeout')


def index(rows):
    by_id = {r['id']: r for r in rows}
    if len(rows) != 500 or len(by_id) != 500 or any(not re.fullmatch('[A-Za-z0-9_-]+', i) for i in by_id):
        raise ValueError('Expected 500 unique case IDs')
    return by_id


def load_pairs(protocol, metrics):
    path = F / 'C' / 'sealed.json'
    sealed = read(path)
    if (metrics['status'] != 'completed' or metrics['stage'] != 'C' or sealed['stage'] != 'C'
            or sealed['model'] != metrics['model'] or metrics['sealed_sha256'] != digest(path)
            or digest(F / 'baseline.jsonl') != protocol['baseline_sha256']
            or not digest(F / 'refs.jsonl') == protocol['refs_sha256'] == metrics['refs_sha256']):
        raise ValueError('Protocol, seal or scoring report mismatch')
    old = index(lines(F / 'baseline.jsonl'))
    refs = index(lines(F / 'refs.jsonl'))
    wins = index(sealed['rows'])
    if not old.keys() == refs.keys() == wins.keys() == {p.stem for p in (F / 'scores').glob('*.json')}:
        raise ValueError('Case populations differ')
    pairs = []
    for sid in sorted(old):
        a, w, b = old[sid], wins[sid], read(F / 'scores' / (sid + '.json'))
        if (b['id'] != sid or b['step_sha256'] != refs[sid]['step_sha256']
                or b['scoring_implementation'] != metrics['scoring_implementation']
                or b['code_sha256'] != hashlib.sha256((w['code'] or '').encode()).hexdigest()
                or b['prompt_tokens'] != w['total_prompt_tokens'] or b['generated_tokens'] != w['total_completion_tokens']
                or b['truncated'] != w['any_truncated'] or b['winner_truncated'] != bool(w['truncated'])
                or b['scoring_timeout'] != (b.get('status') == 'scoring_timeout')
                or a['in_5k_test200'] not in (0, 1)):
            raise ValueError('Case provenance mismatch: ' + sid)
        for r in (a, b):
            if (any(r[k] not in (0, 1) for k in ('valid_any', 'valid_single', 'truncated', 'scoring_timeout'))
                    or r['valid_single'] > r['valid_any'] or any(not 0 <= r[k] <= 1 + 1e-6 for k in IOU)
                    or any(type(r[k]) is not int or r[k] < 0 for k in ('prompt_tokens', 'generated_tokens'))
                    or (r['scoring_timeout'] and any(r[k] for k in IOU))):
                raise ValueError('Invalid case metrics: ' + sid)
        pairs.append((a, b))
    if sum(a['in_5k_test200'] for a, b in pairs) != 200:
        raise ValueError('Expected 200 historical overlap cases')
    return pairs


def compare(pairs):
    n = len(pairs)
    draws = np.random.default_rng(42).integers(n, size=(10000, n))

    def interval(values):
        return np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist()

    def summarize(rows, values):
        stats = {k: mean(r[k] for r in rows) for k in METRICS}
        return dict(stats, n=n, valid_single_count=sum(r['valid_single'] for r in rows),
                    avg_prompt_tokens=mean(r['prompt_tokens'] for r in rows),
                    avg_generated_tokens=mean(r['generated_tokens'] for r in rows),
                    avg_total_tokens=mean(r['prompt_tokens'] + r['generated_tokens'] for r in rows),
                    truncation_count=sum(r['truncated'] for r in rows), truncation_rate=mean(r['truncated'] for r in rows),
                    scoring_timeout_count=sum(r['scoring_timeout'] for r in rows),
                    iou_paper_normalized_ci95=interval(values), reached_0p60=stats[NORM] >= .60,
                    at_least_0p60_count=int(sum(values >= .60)))

    old, new = zip(*pairs)
    x, y = (np.array([r[NORM] for r in rows]) for rows in (old, new))
    a, b = summarize(old, x), summarize(new, y)
    b['winner_truncation_rate'] = mean(r['winner_truncated'] for r in new)
    d = y - x
    delta = {k: b[k] - a[k] for k in (*METRICS, 'avg_prompt_tokens', 'avg_generated_tokens', 'avg_total_tokens')}
    delta.update(iou_paper_normalized_ci95=interval(d), gain=int(sum(d > 1e-6)),
                 tie=int(sum(abs(d) <= 1e-6)), hurt=int(sum(d < -1e-6)))
    strong = (x >= .78) & np.array([bool(r['valid_single']) for r in old])
    return dict(n=n, gen_014=a, abc=b, delta=delta,
                GUARD=dict(pinned_mastered=int(strong.sum()), soft_hurt=int(sum(strong & (d < -.08)))))


def main():
    protocol, metrics = read(F / 'protocol.json'), read(F / 'metrics.json')
    pairs = load_pairs(protocol, metrics)
    total = compare(pairs)
    for key in (*METRICS, 'n', 'valid_single_count', 'avg_prompt_tokens', 'avg_generated_tokens',
                'avg_total_tokens', 'truncation_count', 'truncation_rate', 'winner_truncation_rate',
                'scoring_timeout_count'):
        if not math.isclose(total['abc'][key], metrics['summary'][key], rel_tol=0, abs_tol=1e-10):
            raise ValueError('Score summary mismatch: ' + key)
    total['gen_014']['gate_score'] = protocol['baseline_gate_score']
    total['abc']['gate_score'] = metrics['summary']['gate_score']
    total['delta']['gate_score'] = total['abc']['gate_score'] - total['gen_014']['gate_score']
    report = dict(status='completed', n=500, all=total, model=metrics['model'],
                  baseline_sha256=protocol['baseline_sha256'], refs_sha256=protocol['refs_sha256'],
                  sealed_sha256=metrics['sealed_sha256'], scoring_implementation=metrics['scoring_implementation'],
                  difference='abc minus gen_014', paired_metric=NORM, tie_tolerance=1e-6,
                  ci='paired percentile bootstrap over sorted IDs', resamples=10000, seed=42,
                  truncation='gen_014 historical flag, abc any generation, abc winner reported separately')
    for key, flag in (('overlap200', True), ('other300', False)):
        report[key] = compare([p for p in pairs if p[0]['in_5k_test200'] == flag])

    buf = io.StringIO(newline='')
    writer = csv.writer(buf)
    writer.writerow(['id', 'in_5k_test200', *(arm + '_' + k for arm in ('gen_014', 'abc') for k in COLUMNS),
                     'abc_winner_truncated', 'delta_' + NORM])
    for a, b in pairs:
        writer.writerow([a['id'], int(a['in_5k_test200']), *(+r[k] for r in (a, b) for k in COLUMNS),
                         int(b['winner_truncated']), b[NORM] - a[NORM]])
    write(F / 'paired.csv', buf.getvalue().encode())
    publish(F / 'summary.json', report)


if __name__ == '__main__':
    os.umask(0o077)
    main()

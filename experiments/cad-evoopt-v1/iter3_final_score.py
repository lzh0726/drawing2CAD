"""Score a locked retrieval run against the original frozen C on the same 500 IDs."""
from collections import Counter
from contextlib import redirect_stdout
import fcntl
import hashlib
import io
import os
from statistics import mean

import numpy as np

from bench_manifest import RUN, digest, lines, publish, read, write
from compare_final500 import index, METRICS, NORM

F = RUN/'final500_abc'
O = RUN/'iteration2/final500_bank80'
WORKERS = ('cad_worker_a6000.py', 'cad_worker_bridge.py', 'p0_vllm_holdout.py')
TARGET = .70


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def verify_scores(folder, predictions, refs, fp, scorer, summary):
    check({p.stem for p in (folder/'scores').glob('*.json')} == refs.keys(), 'Score population')
    scores = {}
    for sid, w in predictions.items():
        m = read(folder/'scores'/(sid+'.json'))
        check(scorer.valid_metric(m) and m['id'] == sid and m['scoring_implementation'] == fp
              and m['step_sha256'] == refs[sid]['step_sha256']
              and m['code_sha256'] == hashlib.sha256((w['code'] or '').encode()).hexdigest()
              and m['prompt_tokens'] == w['total_prompt_tokens'] and m['generated_tokens'] == w['total_completion_tokens']
              and m['truncated'] == w['any_truncated'] and m['winner_truncated'] == bool(w['truncated'])
              and m['scoring_timeout'] == (m.get('status') == 'scoring_timeout'), 'Score provenance')
        scores[sid] = m
    for k in METRICS:
        check(abs(mean(r[k] for r in scores.values()) - summary[k]) < 1e-10, 'Score mean mismatch')
    return scores


def compare(old, new, before, after):
    draws = np.random.default_rng(42).integers(500, size=(10000, 500))
    def interval(x):
        return np.quantile(x[draws].mean(axis=1), [.025, .975]).tolist()

    def arm(scores, summary):
        rows = [scores[i] for i in sorted(scores)]
        x = np.array([r[NORM] for r in rows], dtype=float)
        values = {k: mean(r[k] for r in rows) for k in METRICS}
        return dict(values, n=len(rows), valid_single_count=sum(r['valid_single'] for r in rows),
                    scoring_timeout_count=sum(r['scoring_timeout'] for r in rows), gate_score=summary['gate_score'],
                    iou_paper_normalized_ci95=interval(x), reached_0p70=values[NORM] >= TARGET,
                    at_least_0p70_count=int(sum(x >= TARGET))), x

    a, x = arm(old, before)
    b, y = arm(new, after)
    d = y-x
    delta = {k:b[k]-a[k] for k in (*METRICS, 'gate_score')}
    delta.update(iou_paper_normalized_ci95=interval(d), gain=int(sum(d > 1e-6)),
                 tie=int(sum(abs(d) <= 1e-6)), hurt=int(sum(d < -1e-6)))
    strong = (x >= .78) & np.array([bool(old[i]['valid_single']) for i in sorted(old)])
    return dict(abc=a, retrieval=b, delta=delta,
                GUARD=dict(pinned_mastered=int(strong.sum()), soft_hurt=int(sum(strong & (d < -.08)))))


def evaluate():
    lock = read(O/'prediction_lock.json')
    check(lock['protocol_sha256'] == digest(O/'protocol.json')
          and lock['sealed_sha256'] == digest(O/'C/sealed.json'), 'Prediction lock')
    p = read(O/'protocol.json')
    check(p['source_protocol_sha256'] == digest(F/'protocol.json')
          and p['old_seal_sha256'] == digest(F/'C/sealed.json'), 'Source binding')
    source, old, new = read(F/'protocol.json'), read(F/'C/sealed.json'), read(O/'C/sealed.json')
    a, b = index(old['rows']), index(new['rows'])
    check(a.keys() == b.keys() and old['stage'] == new['stage'] == 'C'
          and old['model'] == new['model'] == source['model'] and source['n'] == 500
          and not source['lora'] and digest(F/'images.jsonl') == source['images_sha256'], 'Prediction population')
    tokens = ('total_prompt_tokens', 'total_completion_tokens', 'any_truncated')
    check(all(isinstance(b[i]['arm'], str) and b[i]['arm'] and all(a[i][k] == b[i][k] for k in tokens)
              for i in a), 'Arm or token accounting')

    import score_final500 as scorer
    summary, metrics = read(F/'summary.json'), read(F/'metrics.json')
    hashes = {k:digest(scorer.p1.LEGACY/k) for k in WORKERS}
    fp = ''.join(hashes.values())
    check(hashes == source['implementation'] and summary['n'] == 500
          and digest(F/'summary.json') == read(F/'state.json')['summary_sha256']
          and digest(F/'refs.jsonl') == source['refs_sha256'] == p['refs_sha256'], 'Source fingerprints')
    for report in (summary, metrics):
        check(report['status'] == 'completed' and report['sealed_sha256'] == p['old_seal_sha256']
              and report['refs_sha256'] == p['refs_sha256'] and report['scoring_implementation'] == fp
              and report['model'] == old['model'], 'Historical report')
    refs = index(lines(F/'refs.jsonl'))
    check(refs.keys() == a.keys(), 'Reference population')
    views = read(O/'view_lock.json')
    base = index(lines(F/'baseline.jsonl'))
    check(digest(O/'view_lock.json') == p['views'] == lock['views']
          and digest(F/'baseline.jsonl') == source['baseline_sha256'], 'Input view and split fingerprints')
    members = [[r['id'], views[r['id']], refs[r['id']]['step_sha256'], base[r['id']]['in_5k_test200']]
               for r in lines(F/'images.jsonl')]
    check(scorer.p1.p.digest_json(members) == source['assets'], 'Expected original ordered test views and targets')
    before = summary['all']['abc']
    check(abs(before[NORM] - 0.5992394328691066) < 1e-12, 'Expected original baseline')
    check(all(abs(metrics['summary'][k]-before[k]) < 1e-10 for k in (*METRICS, 'gate_score')), 'Historical means')
    prior = verify_scores(F, a, refs, fp, scorer, before)
    write(O/'refs.jsonl', (F/'refs.jsonl').read_bytes(), immutable=True)
    matches = [i for i in a if not prior[i]['scoring_timeout'] and a[i]['code'] == b[i]['code']
               and bool(a[i]['truncated']) == bool(b[i]['truncated'])]
    for i in matches:
        publish(O/'scores'/(i+'.json'), prior[i])
    prev = scorer.F
    try:
        scorer.F = O
        with redirect_stdout(io.StringIO()):
            result = scorer.assess()
    finally:
        scorer.F = prev
    check(result['status'] == 'completed' and result['sealed_sha256'] == lock['sealed_sha256']
          and result['refs_sha256'] == p['refs_sha256'] and result['scoring_implementation'] == fp
          and lock == read(O/'prediction_lock.json') and digest(O/'protocol.json') == lock['protocol_sha256']
          and all(digest(scorer.p1.LEGACY/k) == h for k,h in hashes.items()), 'Scoring inputs changed')
    current = verify_scores(O, b, refs, fp, scorer, result['summary'])
    comparison = compare(prior, current, before, result['summary'])
    report = dict(status='completed', n=500, all=comparison, target=TARGET,
                  reached_0p70=comparison['retrieval']['reached_0p70'], selection_counts=Counter(r['arm'] for r in b.values()),
                  copied_scores=len(matches), paired_metric=NORM, difference='retrieval minus abc', tie_tolerance=1e-6,
                  ci='paired percentile bootstrap over sorted IDs', seed=42, resamples=10000,
                  scoring_implementation=fp, source_summary_sha256=digest(F/'summary.json'),
                  old_seal_sha256=p['old_seal_sha256'], refs_sha256=p['refs_sha256'],
                  protocol_sha256=lock['protocol_sha256'], sealed_sha256=lock['sealed_sha256'])
    publish(O/'summary.json', report)
    return report


def main():
    os.umask(0o077)
    check(O.resolve() == O and (O/'scores').resolve() == O/'scores' and F.resolve() == F, 'Unexpected paths')
    with (O/'scoring.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return evaluate()


if __name__ == '__main__':
    main()

"""Score only the sealed C predictions on the pinned final 500 references."""
import base64
import hashlib
import os
import re
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from bench_manifest import RUN, digest, lines, publish, read

sys.path.append('/data/lzh/sim_sft_v1')
import phase1 as p1
import phase4 as p4

F = RUN / 'final500_abc'
IOU = ('iou_raw', 'iou_translation_aligned', 'iou_scale_aligned', 'iou_paper_normalized')


def valid_metric(m):
    return (isinstance(m, dict) and m.get('status') in (None, 'scoring_timeout')
            and m.get('valid_any') in (True, False) and m.get('valid_single') in (True, False)
            and m['valid_single'] <= m['valid_any']
            and all(isinstance(m.get(k), (int, float)) and 0 <= m[k] <= 1 + 1e-6 for k in IOU)
            and (m.get('status') != 'scoring_timeout' or not any(m[k] for k in IOU)))


def score(row, ref, scorer):
    blob = Path(ref['step_path']).read_bytes()
    if hashlib.sha256(blob).hexdigest() != ref['step_sha256']:
        raise ValueError('Reference changed')
    code = row['code'] or ''
    meta = dict(id=row['id'], code_sha256=hashlib.sha256(code.encode()).hexdigest(),
                step_sha256=ref['step_sha256'], scoring_implementation=scorer,
                prompt_tokens=row['total_prompt_tokens'], generated_tokens=row['total_completion_tokens'],
                truncated=row['any_truncated'], winner_truncated=bool(row['truncated']))
    path = F / 'scores' / (row['id'] + '.json')
    if path.exists():
        try:
            cached = read(path)
        except ValueError:
            cached = None
        if (valid_metric(cached) and cached.get('scoring_timeout') is False
                and cached.get('status') != 'scoring_timeout'
                and all(cached.get(k) == v for k, v in meta.items())):
            return cached
    metric = p1.transport.metric(p1.runtime, p1.bridge, '```python\n' + code + '\n```',
                                 base64.b64encode(blob).decode())
    if not valid_metric(metric):
        raise RuntimeError('Unexpected scoring response')
    result = {**metric, **meta, 'scoring_timeout': metric.get('status') == 'scoring_timeout'}
    publish(path, result)
    return result


def assess():
    sealed_path, refs_path = F / 'C' / 'sealed.json', F / 'refs.jsonl'
    sealed_sha = digest(sealed_path)
    sealed = read(sealed_path)
    rows = sealed['rows']
    refs_sha = read(F / 'protocol.json')['refs_sha256']
    entries = lines(refs_path)
    refs = {r['id']: r for r in entries}
    if (sealed['stage'] != 'C' or digest(refs_path) != refs_sha
            or len(rows) != 500 or len(entries) != 500 or len(refs) != 500
            or {r['id'] for r in rows} != set(refs)
            or any(not re.fullmatch(r'[A-Za-z0-9_-]+', sid) for sid in refs)):
        raise ValueError('Prediction seal or reference population invalid')
    scorer = ''.join(digest(p1.LEGACY / name) for name in (
        'cad_worker_a6000.py', 'cad_worker_bridge.py', 'p0_vllm_holdout.py'))
    report = dict(model=sealed['model'], stage='C', sealed_sha256=sealed_sha,
                  refs_sha256=refs_sha, scoring_implementation=scorer,
                  truncation_rate_definition='any generation truncated in entire search tree',
                  scoring_timeouts_count_as_zero=True)
    scores, failed = {}, {}
    with ThreadPoolExecutor(max_workers=20) as pool:
        jobs = {pool.submit(score, r, refs[r['id']], scorer): r['id'] for r in rows}
        for job in as_completed(jobs):
            sid = jobs[job]
            try:
                scores[sid] = job.result()
            except Exception as exc:
                # Keep the remaining jobs running. Never turn an infrastructure error into a zero.
                failed[sid] = type(exc).__name__
                print('Scoring failed', sid, failed[sid], flush=True)
    if digest(sealed_path) != sealed_sha or digest(refs_path) != refs_sha:
        raise ValueError('Scoring inputs changed during evaluation')
    if failed:
        publish(F / 'metrics.json', dict(report, status='incomplete', failed_cases=failed,
                                         scored_count=len(scores)))
        raise RuntimeError(f'{len(failed)} unresolved cases. Rerun to resume.')
    metrics = [scores[r['id']] for r in rows]
    summary = p4.summarize(metrics)
    summary['winner_truncation_rate'] = statistics.mean(r['winner_truncated'] for r in metrics)
    report.update(status='completed', summary=summary, geometry_on_all_500=True)
    publish(F / 'metrics.json', report)
    return report


if __name__ == '__main__':
    os.umask(0o077)
    assess()

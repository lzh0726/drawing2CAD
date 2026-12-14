"""Audit unused B revisions for one finished training batch. Never edit the live corpus."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import stage_d as d
from bench_manifest import MAN, RUN, SIM, digest, lines, read, write
from stage_d import check


def revisions(chunk, sid, used):
    folder = chunk / 'B' / sid
    history = read(folder / 'winning.json')['all_events']
    for slot in ('b0_1', 'b0_2', 'b1_1', 'b1_2'):
        path = folder / (slot + '.json')
        if not path.is_file():
            continue
        w = read(path)['candidate']
        if not w['valid_single'] or w['truncated'] or w['finish_reason'] != 'stop' or w['code'].strip() in used:
            continue
        events = w['events']
        check(1 <= len(events) <= 3 and events[-1]['source_response'] == w['source_response'],
              'B response does not match its final event')
        check(any(history[i:i+len(events)] == events for i in range(len(history))), 'Unknown B event sequence')
        for i, event in enumerate(events):
            name = slot + (f'_fix{i}' if i else '') + '.json'
            src = chunk / 'private_receipts' / sid / name
            check(event['source_response'] == str(src) and src.is_file() and src.resolve() == src.absolute(),
                  'Unverified B response')
        yield slot, w


def cached(case, w):
    key = d.sha(w['code'])
    rec = read(d.LABEL / 'scores' / case['id'] / (key + '.json'))
    check(rec['code_sha256'] == key and rec['step_sha256'] == case['step_sha256'], 'Stale primary score')
    return rec['score']


def review(start):
    check(start in range(0, 850, 48), 'Invalid training batch')
    chunk = d.LABEL / f'batch-{start:03}'
    check(read(d.LABEL / 'progress.json')['cases'] >= min(start + 48, 850), 'Batch not yet screened')
    stamps = read(RUN / 'installation.json')['sha256']
    for name in ('stage_d.py', 'native_contract.py', 'evo_search.py'):
        check(digest(d.HERE / name) == stamps[name], 'Changed training contract')
    split, retr = read(SIM / 'split_audit.json'), read(SIM / 'retrieval_audit.json')
    check(split['status'] == retr['status'] == 'passed' and not any(split['intersections'].values())
          and digest(SIM / 'split_audit.json') == retr['split_audit_sha256']
          and digest(SIM / 'phase1_cases.jsonl') == split['phase1_cases_sha256']
          and digest(SIM / 'D_sim.jsonl') == retr['sim_sha256'], 'Training sources changed')
    mine = [r for r in lines(SIM / 'phase1_cases.jsonl') if r['split'] == 'dev_mine']
    pool = {r['id']: r for r in mine + lines(SIM / 'D_sim.jsonl')}
    check(len(pool) == 850 and pool.keys().isdisjoint(x['id'] for x in lines(MAN / 'bench.jsonl')),
          'Unexpected training pool')
    cases = lines(chunk / 'inputs.jsonl')
    ids = [c['id'] for c in cases]
    check(len(ids) == len(set(ids)) == min(48, 850-start) and all(
        c['id'] in pool and pool[c['id']]['images'] == c['images'] for c in cases), 'Unexpected training batch')
    stages, seals = {}, {}
    for st in ('B0', 'A', 'B', 'C'):
        path = chunk / st / 'sealed.json'
        rec = read(path)
        check(rec['model'] == d.ALIAS and rec['stage'] == st and [x['id'] for x in rec['rows']] == ids,
              'Incomplete teacher search')
        seals[st] = digest(path)
        stages[st] = {x['id']: x for x in rec['rows']}

    # Reproduce inclusion from cached scores only. Anchor corroboration cannot change inclusion.
    proc = d.processor()
    priority = {sid: d.prior_score(pool[sid]) for sid in ids}
    with patch.object(d, 'geometry', cached):
        chosen = d.select_batch(ids, pool, stages, chunk, priority, proc, Counter(), need_anchors=False)
    output = RUN / 'diagnostics' / 'reserve_b' / chunk.name
    target = RUN / 'diagnostics' / 'first_batch_supplement' if start == 0 else output
    todo = {}
    for sid in ids:
        if sid in chosen:
            continue
        used = {stages[s][sid]['code'].strip() for s in stages if stages[s][sid].get('code')}
        used.update((read(chunk / 'A' / sid / f'a{i}.json')['code'] or '').strip() for i in range(6))
        for slot, w in revisions(chunk, sid, used):
            item = d.native(pool[sid], w, stages['B0'][sid], chunk)
            if item is None or d.encode(item, proc)[0] is None:
                continue
            used.add(w['code'].strip())
            todo.setdefault(sid, []).append((slot, w, item['source_sha256']))

    def score(sid):
        best = None
        for slot, w, sha in todo[sid]:
            metric = d.geometry(pool[sid], w)
            norm = metric.get(d.NORM, 0.)
            if metric.get('valid_single') and .70 <= norm <= 1 and (best is None or norm > best['norm']):
                best = dict(id=sid, slot=slot, norm=norm, response_sha256=sha, code_sha256=d.sha(w['code']),
                            candidate_sha256=digest(chunk/'B'/sid/(slot+'.json')))
        return best

    sys.path.append(str(d.LZH / 'sim_sft_v1'))
    # This standalone CPU process may only write supplemental geometry to diagnostics.
    with patch.object(d, 'LABEL', target), ThreadPoolExecutor(max_workers=4) as workers:
        rows = [r for r in workers.map(score, todo) if r]
    summary = dict(batch=start, screened=len(ids), primary=len(chosen), reviewed_ids=len(todo),
                   reviewed_codes=sum(map(len, todo.values())), reserve=len(rows))
    result = dict(summary=summary, rows=rows, seals=seals, inputs=digest(chunk/'inputs.jsonl'),
                  stage_d_sha256=stamps['stage_d.py'], applied=False)
    write(output/'review.json', json.dumps(result, sort_keys=True, allow_nan=False).encode(), immutable=True)
    return summary


if __name__ == '__main__':
    os.umask(0o077)
    check(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Run offline with CUDA disabled')
    print(review(int(sys.argv[1])))

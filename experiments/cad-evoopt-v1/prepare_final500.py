"""Bind the authorized test500 to the existing gen_014 run without exposing STEP to search."""
import json
import os
from pathlib import Path
import statistics
import sys

from bench_manifest import RUN, MAN, SIM, digest, read, lines, write, jsonl
sys.path.append('/data/lzh/sim_sft_v1')
import phase1

F = RUN / 'final500_abc'
LEGACY = RUN.parent / 'p0_vllm_test500'
HOLD = Path('/data/lzh/holdout')
GEN = 'gen_014'
MODEL = 'qwen4-35b'
p = phase1.p


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def baseline(rows, overlap, pin, expected):
    folder = LEGACY / GEN
    group_pin = p.digest_json([pin, GEN])
    results = []
    for row in rows:
        sid = row['id']
        pred = read(folder / 'predictions' / (sid + '.json'))
        score = read(folder / 'scores' / (sid + '.json'))
        for entry in (pred, score):
            require(entry['id'] == sid and p.digest_json(entry['payload']) == entry['digest'], 'P0 checksum')
        require(pred['pin'] == group_pin and score['pin'] == p.digest_json([group_pin, pred['digest']]), 'P0 run mismatch')
        payload = score['payload']
        metric = payload['final']
        results.append(dict(id=sid, in_5k_test200=sid in overlap, prompt_tokens=payload['prompt_tokens'],
                            generated_tokens=payload['completion_tokens'], truncated=pred['payload']['truncated'],
                            scoring_timeout=metric.get('status') == 'scoring_timeout', **metric))
    for group, vals in [('all', results), ('overlap200', [r for r in results if r['in_5k_test200']])]:
        old = expected[group]
        require(len(vals) == old['n'], 'P0 count')
        for field in ('valid_single', 'valid_any', *p.IOU):
            require(abs(statistics.mean(r[field] for r in vals) - old['final'][field]) < 1e-10, 'P0 metric mismatch')
    return results


def prepare():
    phase1.integrity()
    require(read(RUN / 'pipeline_state.json')['status'] == 'completed', 'Unfinished validation')
    approved = RUN / 'ablation_ladder_report.json'
    require(digest(approved) == '2b3e1374ee89fe210c003260e68b30b9d1679cbb1ad4c96d65ce04455efc5976', 'Ladder changed')
    ladder = read(approved)
    weights = RUN / 'stage0_judge_release.json'
    require(digest(weights) == ladder['judge_sha256'] and read(weights)['gate_passed'], 'Judge changed')
    old = read(LEGACY / 'protocol.json')
    summary = read(LEGACY / 'summary.json')
    prev = summary['generations'][GEN]
    pin = p.digest_json(old)
    require(old['model'] == MODEL and old['weights'] == '/data/models/Qwen4-35B-A3B'
            and summary['protocol_sha256'] == pin and prev == read(LEGACY / GEN / 'summary.json'), 'Baseline changed')
    revision = read(LEGACY.parent / 'p0_vllm_test500_ops/revision2/operation_protocol.json')
    keys = ['cad_worker_a6000.py', 'cad_worker_bridge.py', 'p0_vllm_holdout.py']
    implementation = {name: digest(phase1.LEGACY / name) for name in keys}
    require(revision['original_pin'] == pin and all(revision['implementation'][k] == v for k,v in implementation.items())
            and ''.join(implementation.values()) == ladder['stages']['base_C']['scoring_implementation'], 'OCCT changed')
    for name, sig in old['files'].items():
        if name.startswith('archive/gen_014/'):
            require(digest(phase1.RSI / name) == sig, 'Generation policy changed')
    items, assets, overlap = p.inputs(HOLD / 'test.jsonl', HOLD / 'steps', None)
    require(assets == old['cases'] and old['test_ids'] == p.TEST_IDS, 'Fixed test assets changed')
    known = {v['id'] for v in lines(SIM / 'phase1_cases.jsonl')}
    known.update(v['id'] for v in lines(MAN / 'bench.jsonl'))
    known.update(v['id'] for v in lines(RUN / 'sft_evo_v2.jsonl'))
    known.update(v['id'] for v in read(RUN / 'stage0_v2_confirmation.json')['cases'])
    require(not known.intersection(x['id'] for x in items), 'Cohort overlap')
    prior = baseline(items, overlap, pin, prev)
    F.mkdir(exist_ok=True)
    require(F.resolve() == F, 'Unexpected output path')
    images, refs, hashes = [], [], []
    for item in items:
        sid = item['id']
        paths = []
        for i, src in enumerate(item['images']):
            src = Path(src)
            require(src == HOLD / 'images' / f'{sid}_{i}.png', 'Unexpected image path')
            dst = F / 'views' / src.name
            require(dst.resolve() == dst, 'Unexpected staged path')
            write(dst, src.read_bytes(), immutable=True)
            dst.chmod(0o400)
            paths.append(str(dst))
        step = HOLD / 'steps' / (sid + '.step')
        require(step.resolve() == step, 'Unexpected reference path')
        images.append({'id':sid, 'images':paths})
        refs.append({'id':sid, 'step_path':str(step), 'step_sha256':digest(step)})
        hashes.append([sid, [digest(Path(v)) for v in paths], refs[-1]['step_sha256'], sid in overlap])
    require(p.digest_json(hashes) == assets, 'Staged assets mismatch')
    for name, records in [('images',images),('refs',refs),('baseline',prior)]:
        dest = F / (name + '.jsonl')
        jsonl(dest,records)
        dest.chmod(0o400)
    protocol = dict(model=MODEL, lora=False, topology='A_mtp', stages=['A','B','C'], n=500,
                    overlap200=len(overlap), excluded_ids_overlap=0, test_ids=old['test_ids'], assets=assets,
                    images_sha256=digest(F/'images.jsonl'), refs_sha256=digest(F/'refs.jsonl'),
                    baseline_sha256=digest(F/'baseline.jsonl'), baseline_pin=pin,
                    baseline_gate_score=prev['all']['gate_score'], old_call_limit=old['max_tokens'],
                    max_tokens=8192, threshold=0.60, metric='iou_paper_normalized',
                    implementation=implementation, policy=digest(weights), validation=digest(approved))
    write(F/'protocol.json', (json.dumps(protocol,sort_keys=True,indent=2)+'\n').encode(),immutable=True)
    print('Verified test, views, overlap, baseline',len(images),8*len(images),len(overlap),
          prev['all']['final']['iou_paper_normalized'],flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    prepare()

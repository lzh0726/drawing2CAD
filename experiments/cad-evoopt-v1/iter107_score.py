"""Score sealed public 2B predictions on the locked 500. The driver publishes the summary."""
import io
import re
from contextlib import redirect_stdout
from pathlib import Path
from statistics import mean

import iter111_audit as audit
import iter3_final_score as paired
from bench_manifest import RUN, digest, lines, read, write

O = RUN/'iteration2/public_2b_fixed'
MODEL = 'ADSKAILab/Zero-To-CAD-Qwen3-VL-2B'


def membership(ids, images):
    from iter4_public_ids import CACHE, REV
    assert digest(O.parent/'official_1m_union/report.json') == '64feee747acd1fd172495f18edae127fd721e6ddd18df0c7d62a04c376aa4fdf'
    receipt = read(O.parent/'official_1m_union/report.json')
    assert receipt['source'] == images and receipt['revision'] == REV
    matches = {}
    for split, shards, count in [('train',2193,979633), ('val',24,10000), ('test',24,10000)]:
        folder = CACHE if split == 'test' else CACHE/split
        files = list(folder.glob('*.json'))
        assert len(files) == shards
        found = set()
        n = 0
        for f in files:
            item = read(f)
            assert item['revision'] == REV and item['name'] == f'data/{split}/{f.stem}.parquet'
            found.update(ids.intersection(item['ids']))
            n += len(item['ids'])
        assert n == count and len(found) == receipt[split]['matched']
        matches[split] = found
    assert len(matches['train']) == 490
    counts = {k:len(v) for k,v in matches.items()}
    assert sum(counts.values()) == len(set.union(*matches.values())) == len(ids) == 500
    counts.update(revision=REV, outside=len(ids-set.union(*matches.values())))
    return matches['train'], counts


def subgroup(ids, public, experiment):
    a,b = [{k:mean(rows[i][k] for i in ids) for k in paired.METRICS} for rows in (public,experiment)]
    return dict(n=len(ids),public_2b=a,experiment=b,delta={k:b[k]-a[k] for k in a})


def evaluate():
    if not __debug__:
        raise RuntimeError('Assertions required')
    passed = audit.audit()
    assert passed['target'] is True and passed['candidate'] >= .70 and passed['n'] == 500
    assert all(f.resolve() == f for f in [O,O/'C',O/'scores',O/'refs.jsonl',O/'metrics.json'])
    lock = read(O/'prediction_lock.json')
    fixed = audit.NEW
    def verify():
        assert lock == read(O/'prediction_lock.json')
        assert lock['protocol_sha256'] == digest(O/'protocol.json')
        assert lock['sealed_sha256'] == digest(O/'C/sealed.json')
        assert passed['summary'] == digest(fixed/'summary.json')
        assert 'iter107_score.py' in p['scripts']
        for name,h in p['scripts'].items():
            assert re.fullmatch(r'\w+\.py',name) and digest(Path(__file__).resolve().with_name(name)) == h

    p = read(O/'protocol.json')
    verify()
    sealed = read(O/'C/sealed.json')
    assert p['n'] == 500 and sealed['stage'] == 'C' and sealed['model'] == p['model'] == MODEL
    assert p['experiment'] == passed['summary'] and p['views'] == digest(fixed/'view_lock.json')
    source = read(fixed/'protocol.json')
    assert source['source_protocol_sha256'] == digest(paired.F/'protocol.json')
    assert p['images_sha256'] == read(paired.F/'protocol.json')['images_sha256'] == digest(paired.F/'images.jsonl')
    public = paired.index(sealed['rows'])
    assert all(isinstance(r['code'],str) and type(r['truncated']) == type(r['any_truncated']) == bool
               and all(type(r[k]) is int and r[k]>=0 for k in ('total_prompt_tokens','total_completion_tokens'))
               for r in public.values())
    prior = read(fixed/'summary.json')
    assert prior['sealed_sha256'] == digest(fixed/'C/sealed.json')
    experiment = paired.index(read(fixed/'C/sealed.json')['rows'])
    assert public.keys() == experiment.keys() == read(fixed/'view_lock.json').keys()
    overlap, counts = membership(set(public),p['images_sha256'])
    assert p['refs_sha256'] == prior['refs_sha256'] == digest(fixed/'refs.jsonl')
    refs = paired.index(lines(fixed/'refs.jsonl'))
    assert refs.keys() == public.keys()
    import score_final500 as scorer
    fp = prior['scoring_implementation']
    assert fp == ''.join(digest(scorer.p1.LEGACY/k) for k in paired.WORKERS)
    ours = prior['all']['retrieval']
    b = paired.verify_scores(fixed,experiment,refs,fp,scorer,ours)
    write(O/'refs.jsonl',(fixed/'refs.jsonl').read_bytes(),immutable=True)
    previous = scorer.F
    try:
        scorer.F = O
        with redirect_stdout(io.StringIO()):
            result = scorer.assess()
    finally:
        scorer.F = previous
    assert result['status'] == 'completed' and result['sealed_sha256'] == lock['sealed_sha256']
    assert result['scoring_implementation'] == fp and result['refs_sha256'] == p['refs_sha256']
    a = paired.verify_scores(O,public,refs,fp,scorer,result['summary'])
    comparison = paired.compare(a,b,result['summary'],ours)
    comparison['public_2b'] = comparison.pop('abc')
    comparison['experiment'] = comparison.pop('retrieval')
    usage = {k:dict(truncated=sum(r['truncated'] for r in rows.values()),
                    winner_truncated=sum(r['winner_truncated'] for r in rows.values()),
                    avg_generated_tokens=mean(r['generated_tokens'] for r in rows.values()))
             for k,rows in [('public_2b',a),('experiment',b)]}
    counts['train_overlap'] = subgroup(overlap,a,b)
    counts['outside_train'] = subgroup(public.keys()-overlap,a,b)
    verify()
    assert fp == ''.join(digest(scorer.p1.LEGACY/k) for k in paired.WORKERS)
    return dict(status='completed',n=500,model=MODEL,all=comparison,overlap=counts,usage=usage,
                difference='experiment minus public_2b',paired_metric=paired.NORM,seed=42,resamples=10000,
                experiment=p['experiment'],scoring_implementation=fp,refs_sha256=p['refs_sha256'],
                protocol_sha256=lock['protocol_sha256'],sealed_sha256=lock['sealed_sha256'])

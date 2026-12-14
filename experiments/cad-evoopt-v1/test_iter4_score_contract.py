"""Test the final score contract in a disposable directory using synthetic IDs and stub geometry."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os

from bench_manifest import publish, jsonl, digest, read
import iter3_final_score as evaluator
import score_final500 as scorer

NORM = evaluator.NORM
OLD = .5992394328691066


def exercise(f, o):
    ids = [f'fake_{i}' for i in range(500)]
    dummy = f/'dummy'
    dummy.write_bytes(b'synthetic')
    views = {i:[i]*8 for i in ids}
    jsonl(f/'images.jsonl', [dict(id=i) for i in ids])
    jsonl(f/'refs.jsonl', [dict(id=i,step_path=str(dummy),step_sha256=digest(dummy)) for i in ids])
    jsonl(f/'baseline.jsonl', [dict(id=i,in_5k_test200=j<200) for j,i in enumerate(ids)])
    members = [[i, views[i], digest(dummy), j<200] for j,i in enumerate(ids)]
    publish(o/'view_lock.json', views)
    hashes = {k:digest(scorer.p1.LEGACY/k) for k in evaluator.WORKERS}
    source = dict(n=500,model='fake',lora=False,implementation=hashes,assets=scorer.p1.p.digest_json(members),
                  images_sha256=digest(f/'images.jsonl'),refs_sha256=digest(f/'refs.jsonl'),
                  baseline_sha256=digest(f/'baseline.jsonl'))
    publish(f/'protocol.json',source)
    rows = [dict(id=i,code=i,arm='base',truncated=False,total_prompt_tokens=8,
                 total_completion_tokens=3,any_truncated=False) for i in ids]
    publish(f/'C/sealed.json',dict(stage='C',model='fake',rows=rows))
    def fake(value):
        return {**{k:value for k in scorer.IOU},'valid_any':True,'valid_single':True} if value else {
            **{k:0 for k in scorer.IOU},'valid_any':False,'valid_single':False,'status':'scoring_timeout'}
    def old_metric(runtime,bridge,code,step):
        return fake(0 if 'fake_499' in code else OLD*500/499)
    with patch.object(scorer,'F',f),patch.object(scorer.p1.transport,'metric',old_metric),redirect_stdout(StringIO()):
        hist=scorer.assess()
    publish(f/'summary.json',dict(hist, n=500,all=dict(abc=hist['summary'])))
    publish(f/'state.json',dict(summary_sha256=digest(f/'summary.json')))
    for w in rows[:250]:
        w.update(arm='changed',code='new_'+w['id'])
    publish(o/'C/sealed.json',dict(stage='C',model='fake',rows=rows[::-1]))
    publish(o/'protocol.json',dict(source_protocol_sha256=digest(f/'protocol.json'),old_seal_sha256=digest(f/'C/sealed.json'),
                                   refs_sha256=source['refs_sha256'],views=digest(o/'view_lock.json')))
    lock=dict(protocol_sha256=digest(o/'protocol.json'),sealed_sha256=digest(o/'C/sealed.json'),views=digest(o/'view_lock.json'))
    publish(o/'prediction_lock.json',dict(lock, sealed_sha256='wrong'))
    try:
        evaluator.main()
        raise AssertionError('Bad seal accepted')
    except ValueError as e:
        assert str(e)=='Prediction lock' and not (o/'scores').exists()
    publish(o/'prediction_lock.json',lock)
    def changed(runtime,bridge,code,step):
        assert 'new_fake_' in code or 'fake_499' in code
        return fake(0 if 'fake_499' in code else .85)
    with patch.object(scorer.p1.transport,'metric',changed):
        result=evaluator.main()
    r=result['all']['retrieval']
    assert result['n']==r['n']==500 and result['copied_scores']==249
    assert r['scoring_timeout_count']==1 and r['valid_single_count']==499
    assert result['reached_0p70'] and abs(r[NORM]-(.85*250/500+OLD*249/499))<1e-12
    assert result['all']['delta']['gain']==250 and result['all']['delta']['tie']==250
    assert digest(f/'summary.json')==read(f/'state.json')['summary_sha256']
    print('PASS synthetic 500, shuffled pairs, timeout retained as zero, 249 reused, 251 rescored, wrong seal rejected')


if __name__=='__main__':
    os.umask(0o077)
    with TemporaryDirectory(dir='/data/lzh/cache/cad_evoopt_v1',prefix='dry_run_') as tmp:
        f=Path(tmp)/'previous'
        f.mkdir()
        o=Path(tmp)/'new'
        with patch.object(evaluator,'F',f), patch.object(evaluator,'O',o):
            exercise(f,o)

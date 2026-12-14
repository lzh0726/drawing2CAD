"""Called by the release driver only, after the independent gate and prediction seal."""
import fcntl
import os
from pathlib import Path

from bench_manifest import RUN, digest, lines, publish, read
from iter3_final_score import F, O as BANK, NORM, WORKERS, check, index
import iter3_final_score as original

O = RUN/'iteration2/final500_pose_agreement'
CONFIRM = O.parent/'confirm512'
BANK_SHA = 'a9b47e0396b957d153a5b252839a8b4efc2b14f68b4aa4aa53a331843f2f1fe2'
MATCH = ('code', 'truncated', 'any_truncated', 'total_prompt_tokens', 'total_completion_tokens')


def release():
    done = read(CONFIRM/'finish/state.json')
    receipt = CONFIRM/'score/report.json'
    check(done['phase']=='completed' and done['qualified'] is True and
          done['summary']==digest(receipt), 'Independent confirmation not released')
    gate = read(receipt)
    check(gate['status']=='completed' and gate['passed'] and gate['fresh_passed'] and
          gate['pooled']['passed'] and gate['pairs']==digest(CONFIRM/'score/paired.json') and
          gate['seal']==digest(CONFIRM/'select/sealed.json'), 'Confirmation seal')
    for group,n in ((gate,512),(gate['pooled'],572)):
        m = group['metrics']
        check(group['n']==n and group['timeouts']==0 and m[NORM]['delta']>=.010 and
              m[NORM]['ci95'][0]>0 and all(m[k]['delta']>=0 for k in ('valid_single','iou_scale_aligned','iou_raw')),
              'Confirmation threshold')
    lock = read(O/'prediction_lock.json')
    p = read(O/'protocol.json')
    check(lock['protocol_sha256']==digest(O/'protocol.json') and lock['sealed_sha256']==digest(O/'C/sealed.json')
          and lock['views']==p['views']==digest(O/'view_lock.json'), 'Prediction seal')
    check(p['confirmation']==done['summary'] and p['incumbent_summary']==BANK_SHA and
          p['n']==500 and p['lora'] is False and p['topology']=='A_mtp' and p['metric']==NORM and
          p['scripts']['iter24_score.py']==digest(Path(__file__)) and
          all(digest(Path(k))==h for k,h in p['scripts'].items()), 'Release protocol')
    return lock,p,gate['scoring']


def evaluate():
    lock,p,fp = release()
    check((O/'scores').resolve()==O/'scores' and F.resolve()==F and BANK.resolve()==BANK,
          'Unexpected score paths')
    import score_final500 as scorer
    check(digest(BANK/'summary.json')==BANK_SHA, 'Expected locked bank80 baseline')
    previous = read(BANK/'summary.json')
    before = previous['all']['retrieval']
    check(previous['n']==500 and previous['status']=='completed' and abs(before[NORM]-.6935629826791098)<1e-12
          and previous['protocol_sha256']==digest(BANK/'protocol.json')
          and previous['sealed_sha256']==digest(BANK/'C/sealed.json')
          and previous['source_summary_sha256']==digest(F/'summary.json')
          and previous['old_seal_sha256']==p['old_seal_sha256']==digest(F/'C/sealed.json')
          and previous['refs_sha256']==p['refs_sha256']==digest(F/'refs.jsonl')
          and previous['scoring_implementation']==fp==''.join(digest(scorer.p1.LEGACY/k) for k in WORKERS),
          'Historical binding')
    bp = read(BANK/'protocol.json')
    check(bp['views']==digest(BANK/'view_lock.json') and read(BANK/'view_lock.json')==read(O/'view_lock.json')
          and bp['source_protocol_sha256']==p['source_protocol_sha256']==digest(F/'protocol.json')
          and all(digest(Path(k))==h for k,h in bp['scripts'].items()), 'Frozen inputs and scripts')
    old,new = (read(folder/'C/sealed.json') for folder in (BANK,O))
    a,b = index(old['rows']),index(new['rows'])
    refs = index(lines(F/'refs.jsonl'))
    check(old['stage']==new['stage']=='C' and old['model']==new['model']==p['model']==bp['model'] and
          a.keys()==b.keys()==refs.keys(), 'Bank80 population')
    historical = original.verify_scores(BANK,a,refs,fp,scorer,before)
    copied = {i for i in a if historical[i]['scoring_timeout'] is False and
              all(a[i][k]==b[i][k] for k in MATCH)}
    for i in copied:
        publish(O/'scores'/(i+'.json'),historical[i])

    # The original evaluator verifies ABC, reuses matching ABC rows and calls the frozen
    # scorer. Prefer the incumbent on overlaps and defer publication until both pairs pass.
    abc_only = set()
    def copy_abc(path,value):
        if path==O/'summary.json':
            return
        check(path.parent==O/'scores', 'Unexpected scorer output')
        if path.stem not in copied:
            publish(path,value)
            abc_only.add(path.stem)

    old_output,old_publish = original.O,original.publish
    try:
        original.O,original.publish = O,copy_abc
        report = original.evaluate()
    finally:
        original.O,original.publish = old_output,old_publish
    after = report['all']['retrieval']
    current = original.verify_scores(O,b,refs,fp,scorer,after)
    check(all(current[i]==historical[i] for i in copied), 'Bank80 reuse mismatch')
    pairing = original.compare(historical,current,before,after)
    pairing['bank80'] = pairing.pop('abc')
    pairing['candidate'] = pairing.pop('retrieval')
    check(abc_only<=a.keys()-copied and release()==(lock,p,fp) and
          digest(BANK/'summary.json')==BANK_SHA, 'Changed inputs or reuse count')
    report.update(vs_bank80=pairing,incumbent_summary=BANK_SHA,confirmation=p['confirmation'],
                  copied_scores=len(copied)+len(abc_only),copied_bank80=len(copied),copied_abc_only=len(abc_only))
    publish(O/'summary.json',report)
    return report


def score():
    os.umask(0o077)
    check(O.resolve()==O and (O/'scoring.lock').resolve()==O/'scoring.lock', 'Unexpected output path')
    with (O/'scoring.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return evaluate()

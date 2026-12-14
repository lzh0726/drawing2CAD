"""Training-only K=1..4 replay. Every possible subset is equally likely within a case."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import os
import numpy as np
from bench_manifest import RUN, read, publish, digest
from stage0_v2 import S, LOCK, REPORT, inputs, interval


def evaluate(slots, sil, value, truth, tau):
    ids = sorted(set(slots) - {None})
    if not ids:
        return np.zeros(6)
    best_sil = max(ids, key=lambda i: sil[i])
    kept = [i for i in ids if sil[i] >= sil[best_sil] - tau]
    pick = max(kept, key=lambda i: value[i])
    free = max(ids, key=lambda i: value[i])
    return np.array([1., truth[best_sil], truth[pick], truth[free],
                     max(truth[i] for i in kept), max(truth[i] for i in ids)])


def main():
    os.umask(0o077)
    old, lock = read(REPORT), read(LOCK)
    assert old['lock_sha256'] == digest(LOCK) and old['gate_passed']
    ids = [r['id'] for r in old['cases']]
    assert len(set(ids)) == len(ids) == 596 and ids == read(S/'rft_confirmation_protocol.json')['ids']
    roll = Path('/data/lzh/runs/rft_iter1/rollout/cases')
    rows, coverage = [], Counter()
    for (sid, x, y, keys), prev in zip(inputs(ids,S/'rft_confirmation',True), old['cases'], strict=True):
        case = read(roll/(sid+'.json'))
        candidates = case['candidates']
        assert case['id'] == sid and len(candidates) == 4
        valid = [c for c in candidates if c['valid_single']]
        # The confirmation cache collapsed repeated ASTs. Restore multiplicity for uniform sampling.
        slots = list(range(len(keys))) + [None]*(4-len(valid))
        for ast,n in Counter(c['ast'] for c in valid).items():
            if n > 1:
                quality = next(c['iou_paper_normalized'] for c in valid if c['ast']==ast)
                i, = np.flatnonzero(np.abs(y-quality) < 1e-8)
                slots.extend([int(i)]*(n-1))
        assert len(slots) == 4
        assert np.allclose(sorted(c['iou_paper_normalized'] for c in valid),
                           sorted(y[i] for i in slots if i is not None), rtol=0, atol=1e-6)
        sil = x[:,0] if keys else []
        value = x@lock['weights'] if keys else []
        per_k = [np.mean([evaluate(sub,sil,value,y,lock['tau_sil']) for sub in combinations(slots,k)],0)
                 for k in range(1,5)]
        assert np.allclose(per_k[-1][[1,2,5]], [prev['legacy'],prev['v2'],prev['oracle']], rtol=0,atol=1e-8)
        rows.append(per_k)
        coverage[prev.get('n_inside',0)] += 1
    scores = np.stack(rows)
    keys = ('valid_single','silhouette','v2','weighted_without_band','oracle_inside_band','oracle_all')
    curve = [dict(k=i+1, **dict(zip(keys,row))) for i,row in enumerate(scores.mean(0))]
    last = scores[:,-1]
    losses = {}
    for name,a,b in [('ranking',4,2),('band',5,4),('total',5,2)]:
        d = last[:,a]-last[:,b]
        losses[name] = dict(mean=float(d.mean()),ci95=interval(d),cases=int((d>1e-6).sum()))
    report = dict(status='completed',source_sha256=digest(REPORT),script_sha256=digest(Path(__file__)),
                  n=len(ids),source='RFT training pilot; retrospective reuse. No new generations or evaluation inputs.',
                  estimator='Uniform subsets of 4 per case including failed slots. Single-solid eligibility. No valid choice scores zero.',
                  curve=curve,band_size_k4=dict(coverage),loss_k4=losses,
                  band_effect_ci95=interval(last[:,2]-last[:,3]),
                  cases_below_060_even_with_oracle=int((last[:,5]<.6).sum()),
                  cases_oracle_ge_060_selected_below=int(((last[:,5]>=.6)&(last[:,2]<.6)).sum()))
    publish(RUN/'diagnostics/replay_budget.json',report)
    for row in curve:
        print(row['k'], [round(row[k],6) for k in keys])
    print(losses, report['band_effect_ci95'], report['cases_oracle_ge_060_selected_below'])


if __name__=='__main__':
    main()

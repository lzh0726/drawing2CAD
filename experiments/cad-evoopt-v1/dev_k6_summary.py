"""Summarize a complete Dev-Evolve Stage A audit without reading CAD files."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np


SELECTORS = ('k0_after_repair', 'silhouette', 'v2', 'consensus', 'close_tie')
METRICS = SELECTORS + ('oracle_all', 'oracle_inside')
EPS = 1e-6
TARGET = .60


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(report):
    rows = report['cases']
    check(report['all_complete'] is True and report['n']==report['total']==len(rows)==60
          and report['stage']=='A' and report['split']=='Dev-Evolve only', 'Expected complete Dev-Evolve Stage A')
    ids = [c['id'] for c in rows]
    check(all(isinstance(i,str) and i for i in ids) and len(set(ids))==60, 'Missing or duplicate IDs')
    counts = Counter()
    for c in rows:
        values, chosen, size, m = c['values'], c['choice'], c['band_size'], c['metrics']
        check(len(values)==6 and all(type(x) in (int,float) and 0<=x<=1+EPS for x in values), 'Invalid six slots')
        check(type(size) is int and 0<=size<=6 and set(chosen)==set(SELECTORS)
              and set(m)==set(METRICS) and chosen['k0_after_repair']==0, 'Invalid choices or band')
        counts[str(size)] += 1
        for name,k in chosen.items():
            empty = size==0 and name!='k0_after_repair'
            check((k is None) if empty else (type(k) is int and 0<=k<6), 'Invalid chosen slot')
            check(abs(m[name]-(0. if k is None else values[k]))<=1e-10, 'Selected score differs from slot')
        check(abs(m['oracle_all']-max(values))<=1e-10, 'Incorrect oracle_all')
        # report_60.json stores band size and oracle_inside but omits the full membership.
        # Verify there exists a band containing all four selectors with this maximum.
        inside = m['oracle_inside']
        included = {chosen[k] for k in SELECTORS[1:]}
        if size:
            check(inside in values and all(values[k]<=inside for k in included)
                  and len(included)+int(not any(values[k]==inside for k in included))<=size
                  and sum(v<=inside for v in values)>=size, 'Impossible oracle_inside')
        else:
            check(inside==max(values)==0, 'Nonzero score with an empty band')
    check(dict(counts)==report['band_counts'], 'Band histogram mismatch')
    rows = sorted(rows,key=lambda c:c['id'])
    scores = {k:np.array([c['metrics'][k] for c in rows],dtype=float) for k in METRICS}
    check(set(report['means'])==set(METRICS) and all(abs(report['means'][k]-v.mean())<=1e-10
          for k,v in scores.items()), 'Mean mismatch')
    return rows,scores


def summarize(report):
    rows,scores = verify(report)
    v2 = scores['v2']
    draws = np.random.default_rng(42).integers(0,60,size=(10000,60))

    def paired(delta):
        means = delta[draws].mean(axis=1)
        return dict(mean_delta=float(delta.mean()),ci95=np.quantile(means,[.025,.975]).tolist(),
                    gain=int(sum(delta>EPS)),tie=int(sum(abs(delta)<=EPS)),hurt=int(sum(delta<-EPS)))

    values = np.array([c['values'] for c in rows],dtype=float)
    best,inside = scores['oracle_all'],scores['oracle_inside']
    runner_up = np.sort(values,axis=1)[:,-2]
    unique = best-runner_up>EPS
    slots = [dict(k=k,mean=float(values[:,k].mean()),
                  unique_best=int(sum(unique & (values[:,k]==best)))) for k in range(6)]
    curve = [dict(K=k+1,oracle_mean=float(v.mean()),at_least_target=int(sum(v>=TARGET)))
             for k,v in enumerate(np.maximum.accumulate(values,axis=1).T)]
    groups = {
        'v2_reached_target':v2>=TARGET,
        'no_candidate_reached_target':best<TARGET,
        'all_target_candidates_outside_band':(best>=TARGET) & (inside<TARGET),
        'target_candidate_inside_but_not_selected':(inside>=TARGET) & (v2<TARGET),
    }
    causes = {k:dict(n=int(mask.sum()),ids=[c['id'] for c,yes in zip(rows,mask) if yes])
              for k,mask in groups.items()}
    return dict(n=60,split=report['split'],stage='A',metric='Norm IoU',target=TARGET,
                bootstrap=dict(seed=42,draws=10000,unit='sorted case ID',interval='paired percentile 95%',
                               direction='method minus v2',tie_tolerance=EPS),
                means={k:float(v.mean()) for k,v in scores.items()},
                relative_to_v2={k:paired(v-v2) for k,v in scores.items()},
                band_loss=dict(outside_exclusion=paired(best-inside),inside_ranking=paired(inside-v2),
                               total=paired(best-v2),band_counts=report['band_counts'],
                               verification='Band members omitted in input. Checked feasibility, not exact membership.'),
                by_slot=slots,oracle_prefix_k0_to_k5=curve,
                threshold_coverage=dict(v2_failures=int(sum(v2<TARGET)),
                                        failures_with_qualifying_candidate=int(sum((v2<TARGET)&(best>=TARGET))),
                                        failures_without_qualifying_candidate=int(sum(best<TARGET))),
                outcome_groups=causes)


def main():
    src,dst = map(Path,sys.argv[1:])
    check(src.resolve()!=dst.resolve(),'Input and output must differ')
    raw = src.read_bytes()
    result = summarize(json.loads(raw))
    result['input_sha256'] = hashlib.sha256(raw).hexdigest()
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf8',dir=dst.parent,delete=False) as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
    os.replace(f.name,dst)


if __name__=='__main__':
    main()

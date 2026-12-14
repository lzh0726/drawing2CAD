"""Paired frozen-choice analysis. No fitting, generation or changes to the selection rules."""
import sys
import os
from collections import Counter
from pathlib import Path
import numpy as np
from bench_manifest import RUN, read, publish

OUT=RUN/'judge_diagnostics'
NAMES=['sil','aspect','edge','shade']


def summarize(split):
    primary=read(RUN/'stage0_judge_calibration.json')
    weights=np.array(primary['weights'])
    if split=='rft':
        fixed=read(RUN/'stage0_rft_confirmation.json')
        assert fixed['status']=='completed' and fixed['weights']==primary['weights']
        expected={k:(v['silhouette_iou'],v['vista_iou']) for k,v in fixed['case_details'].items()}
        base=RUN/'stage0/rft_confirmation'
    else:
        fixed=primary['partitions'][split]
        expected={r['id']:(r['legacy_rank_iou'],r['selected_iou']) for r in fixed['all_case_details']}
        base=RUN/'stage0/features'
    pairs=[]
    stats=[]
    stddev=[]
    top1=Counter()
    for sid,(old_ref,new_ref) in expected.items():
        rows=[read(p) for p in sorted((base/sid).glob('*.json'))]
        if split=='rft':
            rows=[r['payload'] for r in rows]
        if not rows:
            assert old_ref==new_ref==0
            continue
        y=np.array([r['norm_iou'] for r in rows])
        feat=np.array([[[v[name] for name in NAMES] for v in r['views']] for r in rows])
        legacy=np.array([r['legacy'] for r in rows])
        assert np.allclose(legacy,feat[:,:,0].mean(1),atol=1e-10,rtol=0)
        full=feat@weights
        worst_indices=np.argsort(full,axis=1,kind='stable')[:,:2]
        worst=feat[np.arange(len(rows))[:,None],worst_indices]
        parts=(.8*feat.mean(1)+.2*worst.mean(1))*weights
        def rank(w):
            views=feat@w
            return .8*views.mean(1)+.2*np.sort(views,axis=1)[:,:2].mean(1)
        judges={'old':legacy,'new':rank(weights),'mean_only':full.mean(1),'sil_with_worst2':rank(np.array([1.,0.,0.,0.]))}
        for k,name in enumerate(NAMES):
            w=weights.copy()
            w[k]=0.
            judges['omit_'+name]=rank(w/w.sum())
        picks={k:int(v.argmax()) for k,v in judges.items()}
        old,new=picks['old'],picks['new']
        assert abs(y[old]-old_ref)<1e-9 and abs(y[new]-new_ref)<1e-9
        eligible=len(rows)>=2 and np.ptp(y)>1e-6
        stats.append({k:y[i] for k,i in picks.items()})
        if eligible:
            stddev.append(parts.std(0))
            for k,i in picks.items():
                top1[k]+=int(y.max()-y[i]<=1e-6)
        if old==new:
            continue
        def choice(i):
            return dict(key=rows[i]['key'],iou=float(y[i]),sil=float(legacy[i]),judge=float(judges['new'][i]),
                        mean_features=dict(zip(NAMES,feat[i].mean(0).tolist())),
                        worst_2_views=(worst_indices[i]+1).tolist())
        increase=parts[new]-parts[old]
        assert abs(sum(increase)-(judges['new'][new]-judges['new'][old]))<1e-9
        pairs.append(dict(id=sid,old=choice(old),new=choice(new),delta=float(y[new]-y[old]),
                          oracle=float(y.max()),largest_contributor=NAMES[int(increase.argmax())],
                          contributions=dict(zip(NAMES,increase.tolist())),
                          ablations={k:float(y[i]) for k,i in picks.items()}))
    n=len(expected)
    comparisons={}
    for name in stats[0]:
        diffs=np.array([r[name]-r['new'] for r in stats])
        comparisons[name]=dict(selected_iou=float(sum(r[name] for r in stats)/n),top1=int(top1[name]),
            gain_vs_new=int(sum(diffs>1e-6)),loss_vs_new=int(sum(diffs< -1e-6)),
            delta_vs_new=float(diffs.sum()/n))
    groups={}
    for label,rows in [('gain',[r for r in pairs if r['delta']>1e-6]),('loss',[r for r in pairs if r['delta']< -1e-6])]:
        groups[label]={'n':len(rows),'dominant':dict(Counter(r['largest_contributor'] for r in rows)),
                       'sum_iou_change':sum(r['delta'] for r in rows),
                       'edge_higher':sum(r['new']['mean_features']['edge']>r['old']['mean_features']['edge'] for r in rows)}
    evidence=dict(split=split,n=n,comparable=len(stddev),switches=len(pairs),groups=groups,
                  avg_within_case_sd=dict(zip(NAMES,np.mean(stddev,axis=0).tolist())),
                  comparisons=comparisons,changed_pairs=sorted(pairs,key=lambda r:r['delta']))
    publish(OUT/(split+'.json'),evidence)
    print({k:v for k,v in evidence.items() if k!='changed_pairs'})


if __name__=='__main__':
    os.umask(0o077)
    for split in sys.argv[1:]:
        summarize(split)

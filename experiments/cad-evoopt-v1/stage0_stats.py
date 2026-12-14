import json
import os
from pathlib import Path

import numpy as np


def rank(x):
    order=np.argsort(x,kind="stable")
    vals=np.asarray(x)[order]
    r=np.empty(len(x))
    bounds=np.r_[0,1+np.flatnonzero(np.diff(vals)!=0),len(vals)]
    for a,b in zip(bounds,bounds[1:]):
        r[order[a:b]]=(a+b-1)/2
    return r


def group_stats(rows, weights, pinned):
    rows=sorted(rows,key=lambda r:r["key"])
    y=np.array([r["norm_iou"] for r in rows],dtype=float)
    feat=np.array([[[v[k] for k in ("sil","aspect","edge","shade")] for v in r["views"]] for r in rows])
    view_scores=feat@weights.T
    scores=.8*view_scores.mean(axis=1)+.2*np.sort(view_scores,axis=1)[:,:2,:].mean(axis=1)
    scores=np.column_stack([scores,[r["legacy"] for r in rows],[r["three"] for r in rows]])
    chosen=y[np.argmax(scores,axis=0)]
    yr=rank(y);yr-=yr.mean()
    cor=[]
    for s in scores.T:
        sr=rank(s);sr-=sr.mean()
        den=np.linalg.norm(yr)*np.linalg.norm(sr)
        cor.append(float(sr@yr/den) if den else 0.)
    return np.column_stack([np.isclose(chosen,y.max(),rtol=0,atol=1e-6),cor,chosen]),dict(
        count=len(rows),oracle=float(y.max()),production=next((r["norm_iou"] for r in rows if r["key"]==pinned),0.))


def finish(out,collected,splits,pins,protocol_sha,audit):
    grid=np.array([[i,j,k,10-i-j-k] for i in range(11) for j in range(11-i)
                   for k in range(11-i-j)])/10.
    stats={}
    meta={}
    for name,rows in collected.items():
        stats[name],meta[name]=group_stats(rows,grid,pins.get(name))
    def stack(ids):
        return np.stack([stats[x] for x in ids])
    def eligible(names):
        return [n for n in names if len(collected[n])>=2 and
                np.ptp([x["norm_iou"] for x in collected[n]])>1e-6]
    cal=eligible(splits["calibration"])
    train=stack(cal).mean(axis=0)
    best=max(range(len(grid)),key=lambda i:tuple(train[i]))
    names=("vista","gen014_silhouette","prior_three_signal")
    def summarize(matrix):
        return {name:dict(zip(("top1","mean_case_spearman","selected_mean_iou"), map(float,x)))
                for name,x in zip(names,matrix[:,[best,-2,-1],:].mean(axis=0))}
    results={}
    bounds=None
    for split,ids in splits.items():
        used=eligible(ids)
        matrix=stack(used)
        deltas=matrix[:,best,:]-matrix[:,-2,:]
        ci=np.quantile(deltas[np.random.default_rng(42).integers(0,len(used),(10000,len(used)))].mean(axis=1),[.025,.975],axis=0)
        all_present=[k for k in ids if k in stats]
        detail=[{"id":k,**meta[k],"selected_iou":float(stats[k][best,2]),
                 "legacy_rank_iou":float(stats[k][-2,2]),"three_signal_iou":float(stats[k][-1,2])}
                for k in all_present]
        results[split]=dict(total=len(ids),eligible=len(used),eligible_ids=used,
            excluded_single_or_tied_truth=len(ids)-len(used),metrics=summarize(matrix),
            delta_vista_minus_silhouette=dict(zip(("top1","mean_case_spearman","selected_mean_iou"),map(float,deltas.mean(axis=0)))),
            paired_bootstrap_95=dict(zip(("top1","mean_case_spearman","selected_mean_iou"),ci.T.tolist())),
            all_case_selected_iou={method:sum(d[metric] for d in detail)/len(ids) for method,metric in
                    (("vista","selected_iou"),("silhouette_rank","legacy_rank_iou"),("three_signal","three_signal_iou"),
                     ("production_gen014_actual_final","production"),("same_pool_oracle","oracle"))},
            all_case_details=detail)
        if split=="heldout": bounds=ci
    report=dict(status="completed",gate_passed=bool(np.all(bounds[0,:2]>0)),protocol_sha256=protocol_sha,
                weights=grid[best].tolist(),weight_keys=["sil","aspect","edge","shade"],
                candidate_rows=sum(map(len,collected.values())),distinct_cases=len(collected),partitions=results,
                note="Dev-Mine 120 calibration / 80 prespecified holdout. All 60 Dev-Evolve reported descriptively; none used in weight fit. Prior engineering used this development collection. No Val-Gate scores, sealed test access, or online revisions. Targets from raw image envelopes; lack of common camera zoom would make cross-view size ambiguous. Reference scores are used only in calibration/evaluation. Duplicate code hashes removed per case. Archive production chose by a sequential -0.03 revert policy and its realized final is reported separately from pure legacy score argmax.",
                split_intersections=audit["intersections"])
    tmp=out/"stage0_judge_calibration.tmp"
    tmp.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2))
    os.replace(tmp,out/"stage0_judge_calibration.json")
    print(json.dumps({k:report[k] for k in ("status","gate_passed","weights","candidate_rows","protocol_sha256")}),flush=True)

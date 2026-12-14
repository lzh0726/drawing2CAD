"""Offline paired check using only the two published, hashed test500 metric tables."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]/'reports/CAD-EvoOpt-20261213/iteration2'
N='iou_paper_normalized'


def table(name,checksum):
    path=ROOT/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==checksum
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    data={x['case_id']:x for x in rows}
    assert len(rows)==len(data)==500
    return data


def run():
    if not __debug__:raise RuntimeError('Checks disabled')
    report=json.loads((ROOT/'public_2b_audit.json').read_text(encoding='utf-8'))
    src=table('test500_pose_pairs.csv','061d0dba1b4b655292634e9950c87bcbf0a8d6ebb3d013db17eeaff6ee3c3a74')
    dst=table('public_2b_pairs.csv',report['csv_sha256'])
    assert src.keys()==dst.keys()
    ids=sorted(src)
    def col(data,k):
        return np.array([float(data[i][k]) for i in ids])
    summary=report['summary']
    for side in ('public_2b','experiment'):
        block=summary['all'][side]
        for key in (N,'iou_raw','iou_scale_aligned','iou_translation_aligned','valid_single','valid_any'):
            values=col(dst,side+'_'+key)
            assert np.all(np.isfinite(values)) and np.all((0<=values)&(values<=1.000001))
            assert abs(values.mean()-block[key])<1e-10
        assert col(dst,side+'_scoring_timeout').sum()==block['scoring_timeout_count']
    p=col(dst,'public_2b_'+N)
    y=col(dst,'experiment_'+N)
    assert all(src[i]['program']==dst[i]['system_arm'] for i in ids)
    assert np.allclose(y,col(src,'final_norm'),rtol=0,atol=1e-10)
    assert np.allclose(y-p,col(dst,'delta_norm'),rtol=0,atol=1e-12)
    mask=col(dst,'in_1m_train')
    assert sorted(set(mask))==[0,1] and mask.sum()==490
    for k,v in [('train_overlap',1),('outside_train',0)]:
        sub=summary['overlap'][k]
        for key,x in [('public_2b',p),('experiment',y)]:
            assert abs(sub[key][N]-x[mask==v].mean())<1e-10
    draws=np.random.default_rng(42).integers(500,size=(10000,500))
    out={}
    for method,values in [('abc',col(src,'abc_norm')),('bank80',col(src,'bank80_norm')),('final',y)]:
        d=values-p
        out[method]=dict(n=500,norm=values.mean(),delta=d.mean(),
                         ci95=np.quantile(d[draws].mean(axis=1),[.025,.975]).tolist(),
                         gain=int((d>1e-6).sum()),tie=int((abs(d)<=1e-6).sum()),hurt=int((d< -1e-6).sum()))
    delta=summary['all']['delta']
    assert np.allclose(out['final']['ci95'],delta[N+'_ci95'],rtol=0,atol=1e-10)
    assert all(out['final'][k]==delta[k] for k in ('gain','tie','hurt'))
    assert abs(sum(s['contribution'] for s in report['additional_splits'].values())-delta[N])<1e-10
    assert sum(s['n'] for s in report['additional_splits'].values())==500
    return out


if __name__=='__main__':
    print(json.dumps(run(),allow_nan=False))

"""Exploratory gate. The two populations were inspected during development."""
from pathlib import Path
import numpy as np
from bench_manifest import digest,read
from iter9_neighbors import MINE,DEV,I,FIELDS,NORM,OUT as NEAR,pin
from iter9_selective import OUT as MASK,summary,CUT

OUT=I/'rank_disagreement'


def report(split,path):
    prior=read(path/'report.json')
    assert prior['seal']==digest(path/'sealed.json')
    pick=read(path/'sealed.json')
    flag=MASK/(split+'_gate.json')
    assert digest(flag)==read(MASK/(split+'_selected.json'))['gate']
    high=read(flag)
    if split=='mine':
        assert prior['pairs']==digest(path/'paired.json') and read(I/'spatial_mine200/report.json')['timeouts']==0
        rows=read(path/'paired.json')
    else:
        assert prior['pairs']==digest(DEV/'paired.json') and not prior['timeouts']
        rows={r['id']:{k:r['metrics'][v] for k,v in pick[r['id']].items()} for r in read(DEV/'paired.json')}
    assert set(rows)==set(high)==set(pick)
    keys=sorted(rows)
    mask=np.array([high[i] for i in keys])
    def values(k,f=NORM):return np.array([rows[i][k][f] for i in keys],float)
    old,new=values('original'),values('matched')
    assert abs(prior['methods']['matched']['mean'][NORM]-new.mean())<1.e-10
    stats={k:summary(values('original',k),np.where(mask,values('matched',k),values('original',k))) for k in FIELDS}
    q=stats[NORM]
    good=q['delta']>=.01 and q['ci95'][0]>0 and all(stats[k]['delta']>=0 for k in ['valid_single','iou_raw','iou_scale_aligned'])
    return dict(metrics=stats,high=summary(old[mask],new[mask]),low=summary(old[~mask],new[~mask]),
        matched_vs_shuffled=summary(values('shuffled'),new),matched_vs_vision=summary(values('vision'),new),
        times_changed=sum(high[i] and pick[i]['original']!=pick[i]['matched'] for i in keys),
        gate=digest(flag),prior=digest(path/'report.json'),positive=good)


if __name__=='__main__':
    assert CUT==.20 and read(MASK/'protocol.json')['threshold']==CUT
    a,b=report('mine',MINE),report('dev',NEAR)
    pin(OUT/'report.json',dict(threshold=CUT,mine=a,dev=b,passed=a['positive'] and b['positive'],
        script=digest(Path(__file__)),scope='exploratory, requires separate confirmation on Val60'))

"""Grouped replay of the fixed >10% rule on round 78 cached training comparisons."""
from pathlib import Path
import os,hashlib
import numpy as np
from bench_manifest import read,digest,RUN
from iter2_joint import pin

SRC=RUN/'iteration2/stretch_factorial'
OUT=SRC.parent/'substantial_edit'
SOURCE='559b6a9a6fbb02fa4c9a79803f41321c70dfe68bbbe1f838b9a0d50c834f2974'


def group(source):
    return int(hashlib.sha256(('datum79:'+str(source)).encode()).hexdigest(),16)%2


def active(row):
    # Avoid treating exactly ten percent as a large adjustment.
    return any(v<.90 or v>1.10 for v in row['variants'][0][0])


def paired(a,b,groups):
    index,counts=np.unique(groups,return_inverse=True,return_counts=True)[1:]
    d=b-a
    sums=np.zeros((len(counts),3))
    np.add.at(sums,index,d)
    rng=np.random.default_rng(42)
    samples=[]
    for _ in range(40):
        idx=rng.integers(len(counts),size=(250,len(counts)))
        samples.append(sums[idx].sum(1)/counts[idx].sum(1)[:,None])
    draws=np.concatenate(samples)
    return {k:dict(delta=float(d[:,j].mean()),ci95=np.quantile(draws[:,j],[.025,.975]).tolist(),
            up=int((d[:,j]>1.e-6).sum()),down=int((d[:,j]<-1.e-6).sum()),severe=int((d[:,j]<-.10).sum()))
            for j,k in enumerate(('raw','translated','scaled'))}


def result(plan,rows):
    scores=np.array([rows[v['i']]['scores'] for v in plan])
    sources=[v['j'] for v in plan]
    yes=np.array([v['use'] for v in plan])
    before,after=scores[:,0],scores[:,2]
    edited=np.where(yes[:,None],after,before)
    return dict(n=len(plan),sources=len(set(sources)),changed=int(yes.sum()),
        original=before.mean(0).tolist(),selected=edited.mean(0).tolist(),
        all_vs_original=paired(before,after,sources),selected_vs_original=paired(before,edited,sources),
        selected_vs_all=paired(after,edited,sources))


def main():
    assert digest(SRC/'report.json')==SOURCE
    r=read(SRC/'report.json')
    assert digest(SRC/'sealed.json')==r['seal'] and r['odd_cases']==0
    proposals=read(SRC/'sealed.json')['rows']
    plans=[dict(i=i,j=t['j'],q=t['q'],fold=group(t['j']),use=active(t)) for i,t in enumerate(proposals) if not t['cut']]
    partitions=[[v for v in plans if v['fold']==k] for k in range(2)]
    assert [len(p) for p in partitions]==[542,582]
    for key in ('j','q'):
        assert {t[key] for t in partitions[0]}.isdisjoint(v[key] for v in partitions[1])
    assert not active(dict(variants=[[[1.1,.9,1.]]])) and active(dict(variants=[[[.899,1.,1.]]]))
    assert sum(v['use'] for v in partitions[0])==225
    pin(OUT/'plan.json',dict(script=digest(Path(__file__)),source=SOURCE,rows=plans,
        scope='Exploratory training replay. Previous aggregate known. Earlier 542 cases used for diagnosis. 582 held back by source hash for the threshold.',
        rule='No cut. Preserve zero face and longest dimension. Apply full fit only if at least one dimension changes by more than ten percent.',
        gate='On fold 1 require positive raw and scaled lower95 gains over original, no translated mean loss and lower95 raw advantage over always applying the fit. Resample source IDs.'))
    assert digest(SRC/'paired.json')==r['pairs']
    rows=read(SRC/'paired.json')
    left,right=[result(group_rows,rows) for group_rows in partitions]
    measure=right['selected_vs_original']
    ok=all(measure[f]['ci95'][0]>0 for f in ('raw','scaled')) and measure['translated']['delta']>=0 and right['selected_vs_all']['raw']['ci95'][0]>0
    pin(OUT/'report.json',dict(status='completed',n=len(plans),protocol=digest(OUT/'plan.json'),
        development=left,confirmation=right,passed=bool(ok),metrics=['raw','translated','scaled']))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Require assertions')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(13)
    OUT.mkdir(exist_ok=True)
    main()

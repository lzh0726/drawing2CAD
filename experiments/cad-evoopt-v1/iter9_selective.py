"""Freeze a candidate-only high-disagreement switch before evaluating model choices."""
from pathlib import Path
import numpy as np
from bench_manifest import read, digest
from iter2_joint import pin, NORM
from iter8_material import I, SRC, DEV, OUT as GEO, training_code, sha

OUT=I/'selective'
CUT=.20


def prepare():
    g=read(GEO/'retrieved.json')
    assert digest(GEO/'retrieved.json')==read(GEO/'report.json')['retrieved']
    assert read(GEO/'report.json')['passed']
    measurements=I/'fill_candidates/sealed.json'
    assert digest(measurements)==read(I/'fill_vote/protocol.json')['measurements']
    local=read(measurements)
    protocol=dict(threshold=CUT,scope='Dev-Mine200 / Dev60 only. Preserve original choices below threshold.',
       gate='200: gain >= .01 with lower95 >0. Dev60: gain >0. No validity loss or timeout.',
       source=digest(Path(__file__)),checks=digest(GEO/'report.json'),local=digest(measurements),
       priority='compare the first image-only model in both datasets, no optimization on the official evaluation')
    pin(OUT/'protocol.json',protocol)
    for d,split,n in [(SRC,'mine',200),(DEV,'dev',60)]:
        assert digest(d/'sealed.json')==read(d/'report.json')['seal']
        options=read(d/'admitted.json')['neighbors']
        high={}
        for row in read(d/'sealed.json'):
            sid=row['id']
            file=d/'blind'/(sid+'.json')
            assert digest(file)==row['sha']
            data=read(file)
            values=[]
            for j,t in enumerate(options[sid]):
                if d==DEV:
                    key='neighbor'+str(j)
                    if not data['visual'][key]['ok']:continue
                    m=local[sid][key]
                    assert m['ok'] and m['sha']==data['visual'][key]['sha']
                    values.append(m['fill'])
                else:
                    c=data['candidates'][j]
                    if not c['ok']:continue
                    assert c['sha']==sha(training_code(t))
                    prop=g[t['id']]
                    if prop is None:
                        extra=read(I/'material_spread/recovered'/(c['sha']+'.json'))
                        assert extra['program']==c['sha']
                        values.append(extra['fill'])
                    else:values.append(prop[0])
            high[sid]=len(values)>1 and bool(np.ptp(values)>=CUT)
        assert len(high)==n
        pin(OUT/(split+'_gate.json'),high)


def seal():
    assert digest(Path(__file__))==read(OUT/'protocol.json')['source']
    for d,split in [(I/'interval_rank_mine','mine'),(I/'rank_all_dev','dev')]:
        src=d/'sealed.json'
        assert digest(src)==read(d/'report.json')['seal']
        a,b=('current','learned') if split=='mine' else ('before','after')
        high=read(OUT/(split+'_gate.json'))
        picks=read(src)
        assert set(high)==set(picks)
        decisions={i:dict(old=r[a],all=r[b],guarded=r[b] if high[i] else r[a],high=high[i]) for i,r in picks.items()}
        pin(OUT/(split+'_selected.json'),dict(source=digest(src),gate=digest(OUT/(split+'_gate.json')),choices=decisions))


def summary(a,b):
    d=b-a
    draws=np.random.default_rng(42).integers(len(d),size=(10000,len(d)))
    return dict(n=len(d),old=float(a.mean()),new=float(b.mean()),delta=float(d.mean()),
        ci95=np.quantile(d[draws].mean(1),[.025,.975]).tolist(),
        gains=int((d>1.e-6).sum()),losses=int((d< -1.e-6).sum()),
        large_losses=int((d<-.10).sum()),sum_losses=float(d[d< -1.e-6].sum()))


def evaluate():
    report={}
    for d,split in [(I/'interval_rank_mine','mine'),(I/'rank_all_dev','dev')]:
        pick=read(OUT/(split+'_selected.json'))
        assert pick['source']==digest(d/'sealed.json') and pick['gate']==digest(OUT/(split+'_gate.json'))
        choices=pick['choices']
        keys=sorted(choices)
        high=np.array([choices[i]['high'] for i in keys])
        published=read(d/'report.json')
        if split=='mine':
            rows=read(d/'paired.json')
            assert published['timeouts']==0 and read(SRC/'report.json')['timeouts']==0
            old=[rows[i]['current'] for i in keys]
            new=[rows[i]['learned'] for i in keys]
            expected=published['methods']['learned']['mean'][NORM]
        else:
            audit=read(I/'dev8_prior_audit/report.json')
            assert audit['timeouts']==0 and digest(DEV/'paired.json')==audit['paired']
            rows={v['id']:v['metrics'] for v in read(DEV/'paired.json')}
            old=[rows[i][choices[i]['old']] for i in keys]
            new=[rows[i][choices[i]['all']] for i in keys]
            expected=published['metrics'][NORM]['after']
        assert set(rows)==set(choices) and all(q['valid_single'] for q in old+new)
        a,b=[np.array([q[NORM] for q in arr]) for arr in (old,new)]
        assert abs(expected-b.mean())<1.e-9
        mixed=np.where(high,b,a)
        report[split]=dict(old_vs_full=summary(a,b),old_vs_guarded=summary(a,mixed),
            full_vs_guarded=summary(b,mixed),high=summary(a[high],b[high]),low=summary(a[~high],b[~high]),
            high_switch=sum(choices[i]['old']!=choices[i]['guarded'] for i in keys),
            seal=digest(OUT/(split+'_selected.json')),report=digest(d/'report.json'))
    c=report['mine']['old_vs_guarded']
    report.update(passed=c['delta']>=.01 and c['ci95'][0]>0 and report['dev']['old_vs_guarded']['delta']>0,
                  protocol=digest(OUT/'protocol.json'))
    pin(OUT/'report.json',report)
    return report


if __name__=='__main__':
    prepare()
    seal()
    evaluate()

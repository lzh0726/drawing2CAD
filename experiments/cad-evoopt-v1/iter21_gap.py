"""Decompose the attainable Norm gap on Dev-Mine only, using sealed OCCT caches."""
import os
from pathlib import Path
import numpy as np
from bench_manifest import SIM, RUN, read, digest, lines
from iter2_joint import BASE, FIELDS, NORM, RAW, SCALE, pin, sha
from iter2_library import training_code, ix
from iter18_mine import OUT as MINE, ORIG, GEO, EST, MASK
from iter9_selective import summary

OUT=RUN/'iteration2/selection_gap_mine'
REPORTS={MINE:'36aab1f2697779a7f5b2778f5e22df9225fa63fabfa9f57aa766a8e2afad01c0',
         ORIG:'80c6d75cd0e1928a3fd2cccb8b39600336882a46b8fcf124f6446e338b23491e'}


def load():
    for folder,h in REPORTS.items():
        assert digest(folder/'report.json')==h
        r=read(folder/'report.json')
        assert r['n']==200 and not r['timeouts'] and r['seal']==digest(folder/'sealed.json')
        assert r['protocol']==digest(folder/'protocol.json')
    report,old=(read(p/'report.json') for p in (MINE,ORIG))
    fp=report['scoring']
    assert fp==old['scoring']==read(BASE/'metrics/C.json')['scoring_implementation']
    assert report['pairs']==digest(MINE/'paired.json')
    paired=read(MINE/'paired.json')
    plan=read(MINE/'protocol.json')
    seal=read(MINE/'sealed.json')
    assert seal['protocol']==report['protocol'] and seal['admission']==digest(MINE/'admitted.json')
    assert all(digest(Path(k+'.py'))==v for k,v in plan['scripts'].items())
    assert plan['sources']==[digest(d/'sealed.json') for d in (ORIG,GEO,EST/'mine')]
    assert plan['split']==digest(SIM/'split_audit.json') and plan['gallery']==digest(ix.ROOT/'index.json')
    assert plan['mask']==digest(MASK/'mine_gate.json') and read(MASK/'protocol.json')['threshold']==.20
    high=read(MASK/'mine_gate.json')
    audit=read(SIM/'split_audit.json')
    src=SIM/'phase1_cases.jsonl'
    assert audit['status']=='passed' and not any(audit['intersections'].values())
    assert plan['queries']==digest(src)==audit['phase1_cases_sha256']
    assert digest(ix.PARENT)==audit['pool_candidates_sha256']
    refs={r['id']:r['step_sha256'] for r in lines(src) if r['split']=='dev_mine'}
    library={r['id'] for r in lines(ix.PARENT)}
    assert library.isdisjoint(refs)
    near=read(ORIG/'admitted.json')['neighbors']
    admission=digest(ORIG/'admitted.json')
    locked={t['id']:t['sha'] for t in read(ORIG/'sealed.json')}
    assert len(refs)==len(seal['rows'])==200
    assert refs.keys()==locked.keys()==high.keys()==near.keys()==paired.keys()=={t['id'] for t in seal['rows']}
    rows=[]
    for t in seal['rows']:
        i=t['id']
        p=ORIG/'blind'/(i+'.json')
        q=MINE/'blind'/(i+'.json')
        assert digest(p)==locked[i] and digest(q)==t['sha']
        a,b=read(p),read(q)
        assert a['lock']==admission and a['id']==b['answer']['id']==i
        assert b['protocol']==report['protocol'] and b['admission']==seal['admission']
        peers=near[i]
        assert len(a['candidates'])==len(peers)==len({x['key'] for x in peers})==3
        assert all(x['id'] in library for x in peers) and peers[0]['sim']>=peers[1]['sim']>=peers[2]['sim']
        scores={}
        for j,x in enumerate(peers):
            code=training_code(x)
            assert sha(code)==a['candidates'][j]['sha']
            if a['candidates'][j]['ok']:
                scores[j]=read(ORIG/'scores'/(sha(refs[i]+fp+code)+'.json'))
        best3=max(scores.values(),key=lambda m:m[NORM])
        plans=b['plans']
        assert plans['base']==a['arms']['value']
        rotated=plans['pose']=='rotated'
        assert rotated==(b['answer']['choice']!='prior')
        if rotated:
            code=b['answer']['code']
            assert sha(code)==b['answer']['sha']
            scores['rotated']=read(MINE/'scores'/(sha(refs[i]+fp+code)+'.json'))
        assert all(not m['timeout'] and all(0<=m[k]<=1.000001 for k in FIELDS) for m in scores.values())
        assert paired[i]=={arm:scores[j] for arm,j in plans.items()}
        winner=scores[plans['combined']]
        # Keep the deployed candidate on exact Norm ties for the secondary metrics.
        best=max([winner,*scores.values()],key=lambda m:m[NORM])
        rows.append(dict(sim=peers[0]['sim'],high=high[i],rotated=rotated,n3=len(scores)-int(rotated),
            base=scores[plans['base']],selected=winner,oracle3=best3,oracle=best,
            ceilings={k:max(m[k] for m in scores.values()) for k in (SCALE,RAW)}))
    assert sum(x['n3'] for x in rows)==old['usable'] and sum(x['rotated'] for x in rows)==report['changes']['pose']
    for k in FIELDS:
        assert abs(np.mean([x['oracle3'][k] for x in rows])-old['methods']['oracle']['mean'][k])<1.e-9
        assert abs(np.mean([x['selected'][k] for x in rows])-report['methods']['combined'][k]['new'])<1.e-9
    return rows


def describe(rows):
    def values(arm,k=NORM):return np.array([r[arm][k] for r in rows],float)
    before,current,upper=[values(t) for t in ('base','selected','oracle')]
    gain=upper-current
    residual=1.-upper
    assert np.all(gain>=0) and np.allclose(gain+residual,1.-current)
    return dict(n=len(rows),original_candidates=sum(r['n3'] for r in rows),
        scored_pose=sum(r['rotated'] for r in rows),
        mean={t:{k:float(values(t,k).mean()) for k in FIELDS} for t in ('base','selected','oracle3','oracle')},
        independent_ceiling={k:float(values('ceilings',k).mean()) for k in (SCALE,RAW)},
        selection_gap=float(gain.mean()),candidate_gap=float(residual.mean()),
        selection_fraction=float(gain.sum()/(1.-current).sum()) if current.mean()<1 else None,
        missed_gt_010=int((gain>.10).sum()),missed_gt_030=int((gain>.30).sum()),
        below_070_selected=int((current<.70).sum()),below_070_even_best=int((upper<.70).sum()),
        vs_original_losses_gt_010=int((before-current>.10).sum()),
        vs_original_losses_gt_030=int((before-current>.30).sum()))


def main():
    rows=load()
    cuts=np.quantile([r['sim'] for r in rows],[.25,.50,.75])
    for r in rows:r['quartile']=int(np.searchsorted(cuts,r['sim'],side='right'))+1
    def groups(key):
        return {str(v):describe([r for r in rows if r[key]==v]) for v in sorted({r[key] for r in rows})}
    current,upper=[np.array([r[k][NORM] for r in rows]) for k in ('selected','oracle')]
    pin(OUT/'report.json',dict(n=200,status='completed',scope='Dev-Mine retrieval only; descriptive, no new scoring',
        script=digest(Path(__file__)),sources={p.name:v for p,v in REPORTS.items()},
        oracle='Norm best among valid original programs and only the scored pose if present, prefer selected on ties',
        overall=describe(rows),norm_pair=summary(current,upper),
        similarity='First admitted original training neighbor, 8-view descriptor, low to high, ties in upper bin',
        quartile_cuts=cuts.tolist(),by_similarity=groups('quartile'),by_fill_range_ge_020=groups('high')))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    os.umask(0o077)
    main()

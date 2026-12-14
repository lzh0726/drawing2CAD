"""Post-hoc decomposition on two development splits. No new ranking decisions."""
from pathlib import Path
import os
import numpy as np
from bench_manifest import RUN,SIM,digest,lines,read
from iter2_joint import pin,NORM
from iter9_selective import summary
from stage0_calibrate import CEIL
import iter18_dev as dev
import iter21_gap as gap
OUT=RUN/'iteration2/generation_gap'
from score_stage import p1
def verify_id():
    audit=read(SIM/'split_audit.json')
    archive={g:{str(f.relative_to(p1.RSI/'archive'/g)):digest(f) for f in sorted((p1.RSI/'archive'/g).rglob('*'))
                if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc'} for g in p1.GENS}
    signing=dict(manifest=audit['phase1_cases_sha256'],audit=digest(SIM/'split_audit.json'),harness=archive,
        runtime=digest(Path(p1.runtime.__file__)),scorer=digest(p1.LEGACY/'cad_worker_a6000.py'),
        bridge=digest(Path(p1.bridge.__file__)),driver=digest(Path(p1.__file__)),
        transport=digest(Path(p1.transport.__file__)),helpers=digest(Path(p1.p.__file__)),
        model=p1.MODEL,temperature=0,max_tokens=12288,effort='low')
    return p1.p.digest_json(signing),signing['scorer']+signing['bridge']+signing['transport']


def value(m):
    assert 0<=m[NORM]<=1.000001
    return float(m[NORM]) if m['valid_single'] else 0.


def combined(rows):
    # The candidate that wins on ground truth is never written out.
    a=np.asarray(rows,dtype=float)
    retr,gen=a[:,0],a[:,1]
    best=np.maximum(retr,gen)
    return dict(n=len(a),retrieved=float(retr.mean()),generated=float(gen.mean()),best=float(best.mean()),
        recovery=summary(retr,best),reaches_070=int(((retr<.70)&(gen>=.70)).sum()),
        remaining_below_070=int((best<.70).sum()),better_by_010=int((gen>retr+.10).sum()))


def mine(signature,scorer):
    assert digest(Path('iter21_gap.py'))=='4bc203303d28ac8e76c6fa8f09b9ed507ab6c4e409834e280571d9983fc62df6'
    assert digest(gap.OUT/'report.json')=='f9cac1d5d7dc8a336f9682ea02cc10330ddf36ba09e56f082916d73f685b4e55'
    assert digest(SIM/'phase1_summary.json')=='ac2e8ac10f986fd2229dc7ccf3e29806c1ebc02123802a3f1bf0652110e011c7'
    assert digest(CEIL/'summary.json')=='e76dc740e0ba2e8ebea4a4f7a4c5d2a0c5db71ac1d2fc4bad0528be8d3f86a82'
    receipt=read(SIM/'phase1_summary.json')
    assert receipt['pin']==signature and receipt['status']=='completed' and receipt['completed_arms']==520
    assert scorer==read(gap.MINE/'report.json')['scoring']
    hist=read(CEIL/'summary.json')
    assert hist['case_count_unmeasured_scoring_timeout']==0
    for f in ('reference_scores.jsonl','candidate_meta.jsonl'):
        assert digest(CEIL/f)==hist['sha256'][f]
    old=gap.load()
    order=[r['id'] for r in read(gap.MINE/'sealed.json')['rows']]
    meta={q['id']:q for q in lines(CEIL/'candidate_meta.jsonl') if q['split']=='dev_mine'}
    assert len(old)==len(order)==len(meta)==200 and set(order)==set(meta)
    ref={i:{} for i in meta}
    for q in lines(CEIL/'reference_scores.jsonl'):
        i=q['id']
        if i in ref:ref[i][q['key']]=q['metrics']
    records=[]
    for i,r in zip(order,old):
        cached=[]
        for name in ('gen_000','gen_014'):
            q=read(SIM/'phase1'/i/name/'scored.json')
            assert q['gen']==name and q['id']==i and q['pin']==signature and q['reference_status']=='usable'
            assert q['model']==p1.MODEL=='qwen4-35b'
            cached.append(q['stages']['final']['score'])
        score=cached[1]
        assert ref[i][meta[i]['stages']['final']]==score
        assert set(meta[i]['keys'])==ref[i].keys()
        top=max(value(v) for v in ref[i].values())
        assert any(m['valid_single'] for m in ref[i].values()) and top>=value(score)
        records.append(dict(best=value(r['oracle']),selected=value(r['selected']),g000=value(cached[0]),
                            g014=value(score),g014_all=top,old_norm=score[NORM],both=max(top,value(cached[0])),
                            single=bool(score['valid_single']),sim=r['sim']))
    def mean(k):return float(np.mean([r[k] for r in records]))
    prior=hist['dev_mine']
    assert abs(mean('old_norm')-prior['current'][NORM])<1.e-10 and prior['current']['single_count']==sum(r['single'] for r in records)
    assert abs(mean('g014_all')-prior['single_first_step_oracle'][NORM])<1.e-10
    low=[r for r in records if r['best']<.70]
    assert len(low)==57 and sum(map(len,ref.values()))==481
    def group(seq,base='best'):
        return {k:combined([(r[base],r[k]) for r in seq]) for k in ('g000','g014','g014_all','both')}
    return dict(n=200,below=len(low),g014_norm=mean('old_norm'),g014_single=prior['current']['single_count'],
                vs_best=group(records),vs_selected=group(records,'selected'),hard=group(low),
                lowest_sim=group(sorted(records,key=lambda r:r['sim'])[:50]))


def mixed(scorer):
    folder=dev.OUT
    assert digest(folder/'report.json')=='4bebe16ddba2affe8e99ba0fa87900b97c24d0ec91ba3eebd91940409cd5fc13'
    rep=read(folder/'report.json')
    assert rep['scoring']==scorer and not rep['timeouts']
    assert rep['pairs']==digest(folder/'paired.json') and rep['seal']==digest(folder/'sealed.json')
    rows=read(folder/'paired.json')
    source=dev.DEV/'paired.json'
    assert digest(source)==read(dev.GEO/'report.json')['pairs']
    samples=read(source)
    assert len(rows)==len(samples)==60 and set(rows)=={x['id'] for x in samples}
    assert digest(dev.DEV/'sealed.json')==read(dev.DEV/'report.json')['seal']
    files={e['id']:e['sha'] for e in read(dev.DEV/'sealed.json')}
    assert set(files)==set(rows)
    values=[]
    for r in samples:
        v=rows[r['id']]
        assert v['base']==r['metrics'][r['arm']]
        path=dev.DEV/'blind'/(r['id']+'.json')
        assert digest(path)==files[r['id']]
        visual=read(path)['visual']
        assert set(visual)=={'base','joint','neighbor0','neighbor1','neighbor2'}
        assert r['metrics'].keys()=={k for k,t in visual.items() if t['ok']}
        best_gen=max(value(r['metrics'][k]) for k in ('base','joint'))
        retrieval=[value(r['metrics'][k]) if t['ok'] else 0. for k,t in visual.items() if k.startswith('neighbor')]
        if v['pose']!=v['base']:retrieval.append(value(v['pose']))
        chosen=value(v['combined'])
        assert max(best_gen,max(retrieval))>=chosen
        values.append([max(retrieval),best_gen,chosen])
    x=np.asarray(values)
    out=combined(x[:,:2])
    out.update(selected=float(x[:,2].mean()),selection_loss=summary(x[:,2],np.max(x[:,:2],1)),
               retrieval_below=int((x[:,0]<.70).sum()),gen_better=int((x[:,1]>x[:,0]+1e-6).sum()))
    return out


if __name__=='__main__':
    os.umask(0o077)
    if not __debug__:raise RuntimeError('Assertions required')
    signature,scorer=verify_id()
    pin(OUT/'report.json',dict(scope='Development only. Counterfactual best, no deployable predictions. Strict single-solid comparisons.',
        script=digest(Path(__file__)),source=digest(gap.OUT/'report.json'),phase1=digest(SIM/'phase1_summary.json'),
        ceiling=digest(CEIL/'summary.json'),dev=digest(dev.OUT/'report.json'),scoring=scorer,
        mine=mine(signature,scorer),mixed=mixed(scorer)))

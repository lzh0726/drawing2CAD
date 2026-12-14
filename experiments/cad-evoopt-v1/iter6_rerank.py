"""Paired Dev60 rerank; one-shot dependency on the training gate and render manifest."""
import os
import fcntl
import time
from pathlib import Path
from collections import Counter

import numpy as np
from bench_manifest import RUN, MAN, lines, read, publish, digest
from iter2_joint import FIELDS, NORM, pin
from iter2_index import query
from iter6_render_dev import OUT as INPUT, STORE, DEV
import iter5_rank as rank

OUT=RUN/'iteration2/rank_all_dev'


def state(phase,**kw):
    publish(OUT/'state.json',dict(pid=os.getpid(),phase=phase,at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**kw))


def choose(winner, estimate, reg):
    eligible=[k for k in estimate if reg[k]>=reg[winner]-.05]
    pick=max(eligible,key=estimate.get)
    return pick if estimate[pick]>=estimate[winner]+.020 else winner


def select():
    fit=read(rank.OUT/'report.json')
    assert fit['advance'] and fit['weights']==digest(rank.OUT/'weights.npz')
    assert fit['protocol']==digest(rank.OUT/'protocol.json')
    assert read(rank.OUT/'protocol.json')['script']==digest(Path(rank.__file__))
    assert read(INPUT/'report.json')['seal']==digest(INPUT/'sealed.json')
    src=read(INPUT/'sealed.json')
    proto=read(INPUT/'protocol.json')
    assert src['protocol']==digest(INPUT/'protocol.json') and proto['source']==digest(DEV/'sealed.json')
    assert proto['queries']==digest(MAN/'image_dev.jsonl')
    assert proto['rule']=='if interval train gate passes, replace current at predicted gain >=0.02 and registered sil drop <=0.05'
    pin(OUT/'protocol.json',dict(rank=digest(rank.OUT/'report.json'),blind=digest(INPUT/'sealed.json'),seed=42,
          source=digest(Path(__file__)),threshold=.020,mask_drop_limit=.05,gates=proto['gates']))
    with np.load(rank.OUT/'weights.npz',allow_pickle=False) as db:
        model=dict(db)
    choices={}
    for img in lines(MAN/'image_dev.jsonl'):
        sid=img['id']
        record=src['groups'][sid]
        winner=record['winner']
        keys=record['keys']
        est={}
        if record['consistent']:
            candidates=[]
            reg={}
            for k,h in keys.items():
                f=STORE/(h+'.npy')
                r=src['values'][h]
                assert r['ok'] and r['code']==h and r['id']==sid and r['file']==digest(f)
                candidates.append(np.load(f,allow_pickle=False))
                reg[k]=r['reg']
            target=query(img)[0]
            feat,_=rank.signals(np.stack([target]*len(candidates)),np.stack(candidates))
            value=rank.predict(feat.astype('float64'),model)
            assert np.isfinite(value).all()
            est=dict(zip(keys,value.tolist()))
            choice=choose(winner,est,reg)
        else:choice=winner
        choices[sid]=dict(before=winner,after=choice,predicted=est)
    assert len(choices)==len(src['groups'])==60
    pin(OUT/'sealed.json',choices)


def evaluate():
    choices=read(OUT/'sealed.json')
    source=read(INPUT/'sealed.json')
    audit=read(RUN/'iteration2/dev8_prior_audit/report.json')
    assert audit['timeouts']==0 and digest(DEV/'paired.json')==audit['paired']
    rows={r['id']:r for r in read(DEV/'paired.json')}
    assert set(choices)==set(rows)
    counts=Counter()
    def family(k):return 'retrieved' if k.startswith('neighbor') else 'generated'
    for sid,r in choices.items():
        assert r['before']==rows[sid]['arm']
        assert rows[sid]['metrics'].keys()==source['groups'][sid]['keys'].keys()
        if r['before']!=r['after']:counts[family(r['before'])+'_to_'+family(r['after'])]+=1
    draws=np.random.default_rng(42).integers(60,size=(10000,60))
    stats={}
    for k in FIELDS:
        a,b=[np.array([rows[i]['metrics'][choices[i][arm]][k] for i in sorted(rows)],dtype=float)
             for arm in ('before','after')]
        d=b-a
        assert abs(a.mean()-read(DEV/'report.json')['methods']['three']['mean'][k])<1.e-10
        stats[k]=dict(before=float(a.mean()),after=float(b.mean()),delta=float(d.mean()),
                      ci95=np.quantile(d[draws].mean(1),[.025,.975]).tolist(),
                      gain=int((d>1.e-6).sum()),hurt=int((d< -1.e-6).sum()))
    passed=stats[NORM]['delta']>=.01 and stats[NORM]['ci95'][0]>0 and stats['valid_single']['delta']>=0
    publish(OUT/'report.json',dict(n=60,metrics=stats,changes=counts,passed=passed,scoring=audit['scorer'],
          seal=digest(OUT/'sealed.json'),protocol=digest(OUT/'protocol.json'),outputs=digest(DEV/'paired.json')))


def run():
    state('await_render')
    with (INPUT/'lock').open('r') as f:
        fcntl.flock(f,fcntl.LOCK_SH)
        assert read(INPUT/'state.json')['phase']=='completed'
    state('await_rank')
    with (rank.OUT/'handoff.lock').open('r') as f:
        fcntl.flock(f,fcntl.LOCK_SH)
        report=read(rank.OUT/'report.json')
        if not report['advance']:
            state('internal_gate_not_met')
            return
    state('blind_choice')
    select()
    state('score')
    evaluate()
    state('completed')


if __name__=='__main__':
    os.umask(0o077)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:run()
            except Exception:
                state('attention_required')
                raise

"""Prospective confirmation on unselected official validation rows; no holdout files or expert code."""
import hashlib,sys,os,time,fcntl,random
from pathlib import Path
from collections import Counter
import numpy as np
import pyarrow.parquet as pq
from bench_manifest import RUN,SIM,MAN,digest,read,lines,publish,write
from iter2_joint import pin
import iter2_index as ix

ROOT=RUN/'iteration2/confirm512'
OUT=ROOT/'data'
SIM_SRC=Path('/data/lzh/sim_sft_v1')
sys.path.append(str(SIM_SRC))
import split_assets as sa

N=512
BATCH=640
SEED=42


def state(phase,**more):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**more))


def idhash(ids):
    return hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest()


def reserve():
    a=read(SIM/'split_audit.json')
    assert a['status']=='passed' and not any(a['intersections'].values())
    assert a['pool_candidates_sha256']==digest(ix.PARENT)
    assert a['phase1_cases_sha256']==digest(SIM/'phase1_cases.jsonl')
    assert a['source_index_sha256']==digest(ix.TRAIN/'source_index.json')
    assert digest(SIM.parent/'rft_iter1/reference_audit/summary.json')==a['old_reference_audit_sha256']
    old=read(SIM.parent/'rft_iter1/reference_audit/summary.json')
    assert digest(sa.OLD/'cad_worker_a6000.py')==a['reference_worker_sha256']
    assert digest(sa.OLD/'rft_step_reference_probe.py')==old['isolated_probe_sha256']
    assert digest(MAN/'bench.jsonl')==read(RUN/'manifest_audit.json')['blind_manifest']
    history=read(SIM.parent/'p0_vllm_test500_ops/revision2/before_cache_hashes.json')['generations']
    assert all(idhash(g)==a['ids_sha256']['test500'] for g in history.values())
    dev=lines(SIM/'phase1_cases.jsonl')
    val=lines(MAN/'image_val.jsonl')
    assert all(r in lines(MAN/'bench.jsonl') for r in val)
    pool={r['id'] for r in lines(ix.PARENT)}
    tests=set(history['gen_000'])
    groups={k:{r['id'] for r in dev if r['split']==k} for k in ('dev_evolve','dev_mine')}
    groups.update(test500=tests,val_gate={r['id'] for r in val},pool=pool)
    for k,s in groups.items():
        assert idhash(s)==a['ids_sha256'][k] and len(s)==a['counts'][k]
    assert sum(map(len,groups.values()))==len(set.union(*groups.values()))
    return groups,dev+val


def protocol():
    first=RUN/'iteration2/pose_agreement_mine'
    held=RUN/'iteration2/pose_agreement_val'
    pilot=read(held/'report.json')
    assert not pilot['passed'] and pilot['n']==60 and pilot['metrics']['iou_paper_normalized']['delta']>=.01
    assert digest(held/'protocol.json')==pilot['protocol'] and digest(held/'sealed.json')==pilot['seal']
    assert all(digest(Path(name+'.py'))==v for name,v in read(held/'protocol.json')['scripts'].items())
    assert digest(first/'protocol.json')=='79f659caae3d72bb76df8fbdade58462952bdacc16f3a56a81e1e35d51eb7d7a'
    pin(ROOT/'protocol.json',dict(n=N,seed=SEED,batch=BATCH,rule=read(first/'protocol.json')['rule'],
        inputs=digest(ix.TRAIN/'source_index.json'),pool=digest(ix.PARENT),index=digest(ix.ROOT/'index.json'),
        draw='Sorted official 100K validation IDs excluding all prior five sets. Random(42).sample of 640, first 512 eligible. Remove invalid STEP, pixel duplicates in bank/development and within draw. Insufficient valid rows => stop.',
        old_validation=digest(held/'report.json'),base='Frozen Qwen4-35B-A3B A_mtp A+B+C plus joint-B search and 3 neighbors. No LoRA.',
        implementation={f:digest(Path(f)) for f in ['iter20_data.py','evo_search.py','iter18_val.py','iter18_mine.py','iter2_bank.py','iter16_transfer.py','iter13_val.py']},
        rule_source=digest(first/'protocol.json'),probe=digest(Path(sa.__file__)),independent_only=True,
        method='Fixed pose-and-consensus vs bank80 on the same predictions. No scoring before all 512 decisions sealed. No method or sample tuning. No reroll.',
        gate='N=512 all-sample paired frozen OCCT Norm gain >=.010, paired 95% lower >0, Raw Scale valid_single nondecreasing and zero timeouts. Also require pooled 512+60 under the same gate. Do not change the original 60 result.',
        bootstraps=10000,weight='one per query, no exclusions after selection'))


def run():
    groups,past=reserve()
    protocol()
    state('validate_sources',n=0)
    index=read(ix.TRAIN/'source_index.json')
    loc={}
    shards=[f for f in index['files'] if f['rfilename'].startswith('data/val/') and f['rfilename'].endswith('.parquet')]
    assert len(shards)==24
    for j,entry in enumerate(shards):
        path=(ix.TRAIN/entry['rfilename']).resolve()
        assert path.is_relative_to(ix.TRAIN/'data/val') and path.stat().st_size==entry['size']
        assert digest(path)==entry['lfs']['sha256']
        for n,i in enumerate(pq.read_table(path,columns=['uuid'],use_threads=False).column(0).to_pylist()):
            assert i not in loc
            loc[i]=dict(id=i,shard=entry['rfilename'],row=n)
        state('validate_sources',n=j+1)
    eligible=sorted(set(loc)-set.union(*groups.values()))
    assert len(loc)==9734 and len(eligible)==9634
    draw=random.Random(SEED).sample(eligible,BATCH)
    assert len(set(draw))==BATCH and all(set(draw).isdisjoint(g) for g in groups.values())
    pin(OUT/'draw.json',dict(protocol=digest(ROOT/'protocol.json'),rows=[loc[i] for i in draw]))
    state('materialize')
    rows=sa.materialize([loc[i] for i in draw],Path('/data/lzh/cache/cad_evoopt_v1/confirm512'))
    assert [r['id'] for r in rows]==draw
    state('references')
    probe=sa.probe_references(rows,workers=6)
    retry=[r for r in rows if probe[r['id']]['status']=='probe_error']
    if retry:probe.update(sa.probe_references(retry,workers=1))
    assert all(v['status']!='probe_error' for v in probe.values())
    state('duplicates')
    prior={ix.query(r)[1] for r in past}
    for part in read(ix.ROOT/'index.json'):
        path=ix.path(part['shard'])
        assert digest(path)==part['sha']
        with np.load(path,allow_pickle=False) as db:prior.update(db['keys'].tolist())
    seen=set()
    use=[]
    reasons=Counter()
    for r in rows:
        v=probe[r['id']]
        assert v['step_sha256']==r['step_sha256']==digest(Path(r['step_path']))
        if v['status']!='valid':
            reasons[v['status']]+=1
            continue
        h=ix.query(r)[1]
        if h in prior or h in seen:
            reasons['duplicate_pixels']+=1
            continue
        seen.add(h)
        if len(use)<N:use.append(r)
    assert len(use)==N and len(seen)+sum(reasons.values())==BATCH
    ids={r['id'] for r in use}
    overlaps={k:len(g&ids) for k,g in groups.items()}
    assert len(ids)==N and not any(overlaps.values())
    imgs=[dict(id=r['id'],images=r['images']) for r in use]
    refs=[dict(id=r['id'],step_path=r['step_path'],step_sha256=r['step_sha256']) for r in use]
    write(OUT/'images.jsonl',sa.jsonlines(imgs),immutable=True)
    write(OUT/'refs.jsonl',sa.jsonlines(refs),immutable=True)
    pin(OUT/'view_hashes.json',{r['id']:[digest(Path(p)) for p in r['images']] for r in imgs})
    pin(OUT/'report.json',dict(n=N,official=len(loc),available=len(eligible),excluded={k:len(set(loc)&g) for k,g in groups.items()},
        overlaps=overlaps,draw=BATCH,screen=dict(reasons),usable=len(seen),probe_retries=len(retry),
        ordered_views=8*N,unique_ids=idhash(ids),protocol=digest(ROOT/'protocol.json'),
        sampled=digest(OUT/'draw.json'),images=digest(OUT/'images.jsonl'),references=digest(OUT/'refs.jsonl'),
        assets=digest(OUT/'view_hashes.json'),status='passed'))


if __name__=='__main__':
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('verify')
                run()
                state('completed')
            except Exception:
                state('attention_required')
                raise

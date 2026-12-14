"""Frozen training-library screen. RGB ranking first, STEP checks on train, no target labels."""
import os
import sys
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from bench_manifest import RUN, SIM, MAN, lines, digest, publish, read, write
from iter2_joint import pin, sha
import iter2_index as ix


def shortlist(rows,folder):
    assert len(rows)==len({q['id'] for q in rows}) and all(set(q)=={'images','id'} for q in rows)
    assert digest(ix.PARENT)==read(ix.ROOT/'protocol.json')['source']==read(SIM/'split_audit.json')['pool_candidates_sha256']
    x,exclude=zip(*(ix.query(r) for r in rows))
    x=np.stack(x).astype('float32')
    options=[[] for _ in rows]
    exact=Counter()
    n=0
    for part in read(ix.ROOT/'index.json'):
        file=ix.path(part['shard'])
        assert digest(file)==part['sha']
        with np.load(file,allow_pickle=False) as db:
            y=db['desc'].astype('float32')
            ids,keys=db['ids'],db['keys']
        n+=len(ids)
        score=np.zeros((len(x),len(y)),np.float32)
        for k,w in enumerate((.55,.30,.15)):
            a,b=x[:,k],y[:,k]
            dot=a@b.T
            score+=w*dot/((a*a).sum(1)[:,None]+(b*b).sum(1)-dot+1e-6)
        identical=np.isin(keys,exclude)
        if identical.any():
            exact.update(str(v) for v in keys[identical])
            score[:,identical]=-1
        for i,s in enumerate(score):
            selected=np.argsort(-s,kind='stable')[:10]
            options[i].extend((float(s[j]),str(ids[j]),str(keys[j])) for j in selected if s[j]>=0)
            # Keep at most one occurrence of each training render.
            seen=set(); best=[]
            for q in sorted(options[i],key=lambda t:(-t[0],t[1])):
                if q[2] not in seen:
                    seen.add(q[2]);best.append(q)
                    if len(best)==8:break
            options[i]=best
        publish(folder/'scan.json',dict(processed=n,pid=os.getpid()))
    assert n==read(SIM/'split_audit.json')['counts']['pool'] and all(len(a)==8 for a in options)
    return {r['id']:dict(exact_excluded=exact[e],options=[dict(id=s,sim=v,key=h) for v,s,h in opts])
            for r,e,opts in zip(rows,exclude,options)}


def admit(rows,folder):
    sys.path.append('/data/lzh/sim_sft_v1')
    from split_assets import probe_references
    listing=folder/'shortlist.json'
    if not listing.exists():pin(listing,shortlist(rows,folder))
    options=read(listing)
    assert set(options)=={r['id'] for r in rows}
    ids={it['id'] for x in options.values() for it in x['options']}
    train={r['id']:r for r in lines(ix.PARENT)}
    assert not set(options).intersection(train) and ids<=set(train)
    cache=ix.CACHE/'neighbors'
    groups=defaultdict(list)
    for s in sorted(ids):
        if not (cache/s/'checked.json').exists():
            groups[train[s]['shard']].append(train[s])
    def materialize(pair):
        shard,batch=pair
        file=(ix.TRAIN/shard).resolve()
        assert file.is_relative_to(ix.TRAIN/'data/train')
        df=pq.read_table(file,columns=['uuid','step_file','cadquery_file'],use_threads=False)
        records=[]
        for row in batch:
            sid,j=row['id'],row['row']
            assert df.column(0)[j].as_py()==sid and len(sid)==36 and '/' not in sid
            step=df.column(1)[j].as_py()
            code=df.column(2)[j].as_py()
            if not code or not step or not step.lstrip().startswith(b'ISO-10303-21;'):
                pin(cache/sid/'checked.json',dict(status='malformed'))
                continue
            p=cache/sid/'train.step'
            write(p,step,immutable=True)
            write(cache/sid/'train.txt',code,immutable=True)
            records.append(dict(id=sid,step_path=str(p),step_sha256=digest(p)))
        return records
    with ThreadPoolExecutor(max_workers=6) as ex:
        check=[r for block in ex.map(materialize,groups.items()) for r in block]
    if check:
        results=probe_references(check,workers=12)
        for sid,x in results.items():
            if x['status']=='probe_error':
                x=probe_references([next(y for y in check if y['id']==sid)],workers=1)[sid]
            pin(cache/sid/'checked.json',dict(status=x['status'],step=x['step_sha256'],code=digest(cache/sid/'train.txt')))
    verdict={s:read(cache/s/'checked.json') for s in ids}
    valid={}
    for sid,case in options.items():
        eligible=[a for a in case['options'] if verdict[a['id']]['status']=='valid']
        valid[sid]=eligible[:3]
        for a in valid[sid]:
            s=a['id']
            assert digest(cache/s/'train.txt')==verdict[s]['code']
    pin(folder/'admitted.json',dict(n=len(rows),exact_matches_excluded=sum(q['exact_excluded'] for q in options.values()),
                                    verdicts=dict(Counter(v['status'] for v in verdict.values())),neighbors=valid))
    return valid


def training_code(item):
    s=item['id']
    root=ix.CACHE/'neighbors'/s
    r=read(root/'checked.json')
    assert r['status']=='valid' and digest(root/'train.txt')==r['code']
    return (root/'train.txt').read_text()

"""Count shared UUIDs directly in public split columns. The embedding list is incomplete."""
from iter4_public_ids import (OUT, CACHE, MODEL_DATA, REV, MIRROR, UUID, RUN, ThreadPoolExecutor, Path,
                              digest, lines, read, session, publish, hashlib, re, os, fcntl)
from bench_manifest import write

FOLDER=OUT.parent/'official_1m_union'


def universe():
    base=f'/datasets/{MODEL_DATA}'
    filename='embeddings/cad_gen_uuids.txt'
    path=CACHE/'public_ids.txt'
    with session() as http:
        files=http.get(MIRROR+'/api'+base+'/tree/'+REV+'/embeddings',timeout=(5,12)).json()
        entry=next(x for x in files if x['path']==filename)
        assert entry['size']==entry['lfs']['size']==36986421
        if not path.is_file():
            with http.get(MIRROR+base+'/resolve/'+REV+'/'+filename,stream=True,timeout=(10,35)) as r:
                assert r.status_code==200
                data=r.raw.read(entry['size']+1)
                assert len(data)==entry['size'] and hashlib.sha256(data).hexdigest()==entry['lfs']['oid']
                write(path,data,immutable=True)
        assert digest(path)==entry['lfs']['oid']
    ids=path.read_text().splitlines()
    assert len(ids)==999633 and all(re.fullmatch(UUID,s) for s in ids)
    return set(ids),digest(path)


def check():
    import time
    from collections import Counter
    from iter4_public_ids import collect
    prev=read(OUT/'report.json')
    with session() as http:
        info=http.get(f'{MIRROR}/api/datasets/{MODEL_DATA}',timeout=(5,15)).json()
    assert prev['revision']==REV==info['sha']
    src=RUN/'final500_abc/images.jsonl'
    assert digest(src)==prev['source']==read(RUN/'final500_abc/protocol.json')['images_sha256']
    cases={q['id'] for q in lines(src)}
    assert len(cases)==500
    universe_ids,h=universe()
    seen={}
    report=dict(fixed=500,source=prev['source'],dataset=MODEL_DATA,revision=REV,public_ids_sha256=h,
        embedding_rows=999633,embedding_distinct=len(universe_ids),missing_fixed_from_embeddings=len(cases-universe_ids),
        script=digest(Path(__file__)),collector=digest(Path('iter4_public_ids.py')),
        method='direct local membership check on UUID columns from all public data splits; no geometries or images downloaded')
    for split,count,n in [('test',24,10000),('val',24,10000),('train',2193,979633)]:
        files=sorted(r['rfilename'] for r in info['siblings'] if r['rfilename'].startswith('data/'+split+'/') and r['rfilename'].endswith('.parquet'))
        assert len(files)==len(set(files))==count
        ids=Counter()
        failed=Counter()
        def fetch(name):
            try:return collect(name)['ids']
            except RuntimeError:raise
            except Exception as exc:return type(exc).__name__
        for start in range(0,count,12):
            with ThreadPoolExecutor(max_workers=3) as pool:
                for part in pool.map(fetch,files[start:start+12]):
                    if isinstance(part,str):failed[part]+=1
                    else:ids.update(part)
            publish(FOLDER/'state.json',dict(pid=os.getpid(),phase=split,checked=min(start+12,count),shards=count,
                    matches=len(cases.intersection(ids)),rows=sum(ids.values()),failures=dict(failed),time=time.time()))
            if sum(failed.values())>=4:raise RuntimeError('Public UUID audit incomplete')
        if failed:raise RuntimeError('Missing shards')
        assert sum(ids.values())==n
        seen[split]=set(ids)
        report[split]=dict(n=n,distinct=len(ids),shards=count,matched=len(cases.intersection(ids)))
        if split=='test':
            assert hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest()==prev['index_hash']
            assert report['test']['matched']==prev['test_member_count']
        if split=='val':
            publish(FOLDER/'split_precheck.json',dict(report,train_checked=False))
    report['outside']=len(cases-set.union(*seen.values()))
    report['shared_across_splits']=len(cases & ((seen['train'] & seen['test']) | (seen['train'] & seen['val']) | (seen['test'] & seen['val'])))
    report['distinct_all']=len(set.union(*seen.values()))
    publish(FOLDER/'report.json',report)
    publish(FOLDER/'state.json',dict(pid=os.getpid(),phase='completed',time=time.time()))


if __name__=='__main__':
    os.umask(0o077)
    FOLDER.mkdir(parents=True,exist_ok=True)
    with (FOLDER/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (FOLDER/'report.json').exists():
            try:check()
            except Exception as exc:
                publish(FOLDER/'failure.json',dict(pid=os.getpid(),reason=type(exc).__name__))
                raise SystemExit(1)

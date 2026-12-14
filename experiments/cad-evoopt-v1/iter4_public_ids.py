"""Check 1M test membership only. Never submit any project identifier to the Hub."""
import fcntl
import hashlib
import io
import mmap
import os
from pathlib import Path
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import pyarrow.parquet as pq
import requests

from bench_manifest import RUN, read, lines, digest, publish

MODEL_DATA='ADSKAILab/Zero-To-CAD-1m'
REV='09dbd1805a5e73a2757f380b93042b8089cd4f3f'
MIRROR='https://hf-mirror.com'
OUT=RUN/'iteration2/official_1m_split'
UUID=r'[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}'
CACHE=Path('/data/lzh/cache/cad_evoopt_v1')/'public_1m_uuid'/REV


def session():
    http=requests.Session()
    http.trust_env=False
    return http


def collect(name):
    assert re.fullmatch(r'data/(?:test|val|train)/[a-zA-Z_0-9-]+\.parquet',name)
    url=f'{MIRROR}/datasets/{MODEL_DATA}/resolve/{REV}/{name}'
    folder=Path(name).parent.name
    path=(CACHE if folder=='test' else CACHE/folder)/(Path(name).stem+'.json')
    if path.is_file():
        result=read(path)
        assert result['revision']==REV and result['name']==name
        return result
    with session() as http:
        def fragment(spec):
            with http.get(url,headers={'Range':'bytes='+spec,'Accept-Encoding':'identity'},
                          stream=True,timeout=(8,20)) as response:
                if response.status_code==429:
                    raise RuntimeError('Rate limited')
                assert response.status_code==206 and urlparse(response.url).scheme=='https'
                start,end,size=map(int,re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers['Content-Range']).groups())
                assert 0<=start<=end<size<=2**32 and end-start<2**20
                assert spec==f'{start}-{end}' or spec=='-8' and start==size-8 and end==size-1
                data=response.raw.read(end-start+1)
                assert len(data)==end-start+1
                return data,size
        tail,n=fragment('-8')
        assert tail[4:]==b'PAR1'
        pos=n-8-int.from_bytes(tail[:4],'little')
        footer,size=fragment(f'{pos}-{n-1}')
        assert n==size and footer[-8:]==tail
        meta=pq.read_metadata(io.BytesIO(b'PAR1'+footer))
        index=meta.schema.names.index('uuid')
        chunks=[]
        for j in range(meta.num_row_groups):
            c=meta.row_group(j).column(index)
            a=c.dictionary_page_offset or c.data_page_offset
            b=a+c.total_compressed_size-1
            assert c.path_in_schema=='uuid' and 4<=a<=b<pos
            chunks.append((a,b))
        with mmap.mmap(-1,n) as buf:
            buf[:4]=b'PAR1'
            buf[pos:]=footer
            for a,b in chunks:
                payload,size=fragment(f'{a}-{b}')
                assert n==size
                buf[a:b+1]=payload
            ids=pq.ParquetFile(buf).read(columns=['uuid'],use_threads=False).column(0).to_pylist()
        assert len(ids)==meta.num_rows and all(re.fullmatch(UUID,i) for i in ids)
        result=dict(revision=REV,name=name,ids=ids,downloaded=len(footer)+8+sum(b-a+1 for a,b in chunks))
        publish(path,result)
        return result


def robust(name):
    for k in range(3):
        try:return collect(name)
        except Exception as exc:
            if k==2:return dict(failure=type(exc).__name__)


def run():
    with session() as http:
        meta=http.get(f'{MIRROR}/api/datasets/{MODEL_DATA}',timeout=(6,15)).json()
    assert meta['sha']==REV
    files=sorted(s['rfilename'] for s in meta['siblings'] if s['rfilename'].startswith('data/test/') and s['rfilename'].endswith('.parquet'))
    assert len(set(files))==len(files)==24
    with ThreadPoolExecutor(max_workers=4) as pool:
        entries=list(pool.map(robust,files))
    errors=[e['failure'] for e in entries if 'failure' in e]
    if errors:
        publish(OUT/'failed.json',dict(errors=errors))
        raise RuntimeError('Incomplete public index')
    public=[v for r in entries for v in r['ids']]
    assert len(public)==len(set(public))==10000
    src=RUN/'final500_abc'
    image_manifest=src/'images.jsonl'
    assert read(src/'protocol.json')['images_sha256']==digest(image_manifest)
    cohort=[r['id'] for r in lines(image_manifest)]
    assert len(cohort)==len(set(cohort))==500
    match=len(set(public).intersection(cohort))
    publish(OUT/'report.json',dict(revision=REV,dataset=MODEL_DATA,split='test',public_n=len(public),file_count=len(files),
            index_hash=hashlib.sha256('\n'.join(sorted(public)).encode()).hexdigest(),source=digest(image_manifest),
            fixed_n=len(cohort),test_member_count=match,not_in_public_test=len(cohort)-match,
            downloaded_bytes=sum(r['downloaded'] for r in entries),column='uuid',script=digest(Path(__file__)),
            method='public metadata and UUID column ranges only. Local intersection, no project data sent.'))


if __name__=='__main__':
    os.umask(0o077)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():run()

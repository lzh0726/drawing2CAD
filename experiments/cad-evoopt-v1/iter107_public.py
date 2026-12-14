"""Cache the public 2B reference model only. No inference, user data or remote code."""
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

import requests
from bench_manifest import RUN, digest, publish, write

MODEL='ADSKAILab/Zero-To-CAD-Qwen3-VL-2B'
REV='8cf9260904aa6eb29f0826e3585f25b7df61ff89'
WEIGHT='model.safetensors'
SIZE=4255140312
SHA='eb304076affe24c3ca50972057a1c9e6310359b4eb294c2a4f6d584c231343cd'
BLOBS={
    'chat_template.json':'e49e75bdda104c8de941eb20e0b3765184fb27bc',
    'config.json':'712a1c7294a489dce13a882ce6ca357e9a42bf6e',
    'generation_config.json':'a811a763dedb8d7dfd07cd05e3f177c1a1473beb',
    'merges.txt':'20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0',
    'preprocessor_config.json':'2ea84a437d448ff71b08df68fdd949d5cc4ebb64',
    'tokenizer.json':'c6cc1014128b19d1fc46b1d30a23e3b1d35db421',
    'tokenizer_config.json':'d3d3763207692c78780f4bf42d4dadf49a5c8012',
    'video_preprocessor_config.json':'3ba673a5ad7d4d13f54155ecd38b2a94a6dac8fe',
    'vocab.json':'4783fe10ac3adce15ac8f358ef5462739852c569'}
CACHE=Path('/data/lzh/cache/cad_evoopt_v1/zero_2b')/REV
OUT=RUN/'iteration2/public_2b_assets'


def check_blob(name,raw):
    assert hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()==BLOBS[name]


def verify(file):
    assert file.resolve()==file and file.stat().st_size==SIZE
    with file.open('rb') as src:
        assert hashlib.file_digest(src,'sha256').hexdigest()==SHA
    for name in BLOBS:
        check_blob(name,(CACHE/name).read_bytes())


def state(phase,**kw):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**kw))


def receive(session,name,start=None):
    url=f'https://hf-mirror.com/{MODEL}/resolve/{REV}/{name}'
    headers={'Accept-Encoding':'identity'}
    if start is not None:
        end=min(start+64*1024**2,SIZE)-1
        headers['Range']=f'bytes={start}-{end}'
    for attempt in range(3):
        try:
            with session.get(url,headers=headers,timeout=(10,60),stream=True) as r:
                r.raise_for_status()
                assert r.url.startswith('https://')
                if start is not None:
                    assert r.status_code==206 and r.headers['Content-Range']==f'bytes {start}-{end}/{SIZE}'
                    data=r.raw.read(end-start+1)
                    assert len(data)==end-start+1
                else:
                    assert r.status_code==200
                    data=r.raw.read(8*1024**2)
                    check_blob(name,data)
                return data
        except (requests.RequestException,OSError,AssertionError):
            if attempt==2:raise
            time.sleep(2**attempt)


def cache():
    assert CACHE.resolve()==CACHE
    CACHE.mkdir(parents=True,exist_ok=True)
    dest=CACHE/WEIGHT
    partial=CACHE/(WEIGHT+'.part')
    assert partial.resolve()==partial and dest.resolve()==dest
    with requests.Session() as http:
        http.trust_env=False
        for k in BLOBS:
            state('config',file=k)
            f=CACHE/k
            if not f.exists():write(f,receive(http,k),immutable=True)
            check_blob(k,f.read_bytes())
        if not dest.exists():
            with partial.open('ab') as out:
                while out.tell()<SIZE:
                    state('weights',n=out.tell(),total=SIZE)
                    out.write(receive(http,WEIGHT,out.tell()))
                    out.flush()
                    os.fsync(out.fileno())
    state('verify')
    verify(dest if dest.exists() else partial)
    if not dest.exists():partial.rename(dest)
    cfg=json.loads((CACHE/'config.json').read_bytes())
    assert cfg['architectures']==['Qwen3VLForConditionalGeneration'] and cfg['dtype']=='bfloat16'
    report=dict(status='completed',name=MODEL,revision=REV,sha256=SHA,size=SIZE,git_blobs=BLOBS,
                files={k:digest(CACHE/k) for k in BLOBS},script=digest(Path(__file__)))
    write(OUT/'report.json',json.dumps(report,sort_keys=True).encode(),immutable=True)
    state('completed',n=SIZE,total=SIZE)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    os.umask(0o077)
    assert OUT.resolve()==OUT and not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:cache()
        except Exception as e:
            state('attention_required',reason=type(e).__name__)
            raise SystemExit(1) from None

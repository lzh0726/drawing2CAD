"""Replay the over-limit training query only, without changing the scoring function."""
import base64,fcntl,importlib.util,os
from pathlib import Path
from bench_manifest import read,digest,write
from iter2_joint import pin,sha,FIELDS
from iter5_voxel import population
from score_stage import p1

BASE=p1.LEGACY
ROOT=Path('/data/lzh/runs/cad_evoopt_v1/iteration2/resize_physical')
DEST=ROOT.parent/'resize_transport'
LOCAL=Path('packet88').resolve()
SEAL='b3e44cb1bd723a461bb142c403fa2e5cb264c3521cc73704b1cea86278237479'
PLAN='23eaf669317976135faa5d8d490fdaf0292170a188814623ad35ea3dc13c6948'


def install():
    w,b=BASE/'cad_worker_a6000.py',BASE/'cad_worker_bridge.py'
    assert digest(w)=='e01d4ba71fff9782e364c5ad81801a50ff45ec1df0d9e7e555335d6cb1a9fa8d'
    assert digest(b)=='5ca653c714fa408e82fc18fa7fbb3f9a8b75df7a72bd4c296c810ac551617681'
    assert digest(BASE/'p0_vllm_holdout.py')=='04cfd55d3ae6a8214ee980550c142ee8aed49ae1d84bbb36db1c170c02eda809'
    old=b'sys.stdin.buffer.read(32 * 1024**2)'
    new=old.replace(b'32',b'40')
    body=w.read_bytes()
    assert body.count(old)==1 and new not in body
    assert LOCAL.parent==Path('/data/lzh/cad_evoopt_v1')
    write(LOCAL/w.name,body.replace(old,new),immutable=True)
    assert (LOCAL/w.name).read_bytes().replace(new,old)==body
    write(LOCAL/b.name,b.read_bytes(),immutable=True)
    spec=importlib.util.spec_from_file_location('packet88_bridge',LOCAL/b.name)
    api=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    return api


def run():
    assert digest(ROOT/'sealed.json')==SEAL and digest(ROOT/'protocol.json')==PLAN
    assert read(ROOT/'state.json')['phase']=='attention_required'
    seal=read(ROOT/'sealed.json')
    cfg=read(ROOT/'protocol.json')
    assert seal['protocol']==PLAN and len(seal['rows'])==len(cfg['tasks'])==658
    assert all(digest(Path(n+'.py'))==v for n,v in cfg['scripts'].items())
    assert not (ROOT/'report.json').exists() and not (ROOT/'paired.json').exists()
    api=install()
    items,train,_=population()
    fp=''.join(digest(BASE/k) for k in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    jobs=[]
    prior={}
    big=[]
    for j,t in enumerate(cfg['tasks']):
        assert t['q'] in train
        ref=items[t['q']]
        p=Path(ref['step_path']).resolve()
        assert p.is_relative_to(Path('/data/lzh/cache/sim_sft_v1/pool_assets'))
        f=ROOT/'blind'/f'{j:03d}.json'
        assert digest(f)==seal['rows'][j]
        v=read(f)
        size=(p.stat().st_size+2)//3*4
        if size>32*1024**2:big.append(j)
        for code in dict.fromkeys(v[k] for k in ('original','cut','final')):
            dest=ROOT/'scores'/(sha(ref['step_sha256']+fp+code)+'.json')
            if dest.is_file() and j!=246:prior[dest.name]=digest(dest)
            assert size+6*len(code)+4096 < (40 if j==246 else 32)*1024**2
            if j==246 or (j==0 and not jobs):jobs.append((j,ref,p,code,dest))
    assert big==[246] and len(prior)==515 and jobs[0][0]==0 and jobs[0][4].is_file()
    pin(DEST/'protocol.json',dict(seal=SEAL,plan=PLAN,prior=prior,script=digest(Path(__file__)),
        worker=digest(LOCAL/'cad_worker_a6000.py'),original=fp,change='Only stdin read 32 to 40 MiB. Training index 246 only. Control index 0 first.'))
    receipts=[]
    for j,r,p,code,out in jobs:
        assert digest(p)==r['step_sha256']
        step=base64.b64encode(p.read_bytes()).decode()
        path=DEST/out.name
        if not path.is_file():
            v=p1.transport.metric(p1.runtime,api,'```python\n'+code+'\n```',step)
            assert v.get('status')!='scoring_timeout' and all(0<=v[k]<=1.000001 for k in FIELDS)
            pin(path,dict(**{k:v[k] for k in FIELDS},timeout=False))
        row=read(path)
        if j==0:
            assert row['valid_single'] and all(abs(row[k]-read(out)[k])<=1.e-9 for k in FIELDS)
        else:
            pin(out,row)
            assert read(out)==row
        receipts.append(dict(index=j,bytes=len(step),cache=out.name,sha=digest(out),single=bool(row['valid_single'])))
    assert all(digest(ROOT/'scores'/k)==v for k,v in prior.items())
    pin(DEST/'report.json',dict(status='completed',n=len(receipts)-1,control=True,existing=len(prior),receipts=receipts,
            protocol=digest(DEST/'protocol.json'),source=SEAL,change='Only stdin read limit for one training item; OCCT calculation byte identical.'))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(14)
    DEST.mkdir(exist_ok=True)
    with (ROOT/'lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (DEST/'report.json').exists():run()
        assert read(DEST/'report.json')['source']==SEAL

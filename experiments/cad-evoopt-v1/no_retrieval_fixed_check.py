"""Freeze once against the independent protocol. No reference or score read during CAD search."""
import base64
import fcntl
import hashlib
import os
from pathlib import Path
import sys
import subprocess
import time
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np

from bench_manifest import RUN,SIM,digest,read,lines,publish
from iter2_joint import pin,sha,FIELDS,NORM,RAW,SCALE

NR=RUN/'no_retrieval'
OUT=NR/'frozen_union_v1'
ABC=RUN/'final500_abc'
FRESH=NR/'fresh128_v1/prospective'
N=500
METHOD='union'
RULING='1adeafa4e738512a1ce5c99a9e1b4901609e75335c55f11eee678cf200857b8a'


def log(phase,**v):
    publish(OUT/'progress.json',dict(phase=phase,pid=os.getpid(),time=time.time(),**v))


def rule():
    f=FRESH/'protocol.json'
    assert digest(f)==RULING
    p=read(f)
    assert p['split']==digest(FRESH.parent/'split/report.json') and p['retrieval'] is False
    assert all(digest(Path(k+'.py'))==v for k,v in p['files'].items())
    assert p['weights']==[digest(NR/k) for k in ('material32_v2/material.safetensors','material64_v1/field.safetensors')]
    return dict(source=RULING,n=N,model='qwen4-35b',retrieval=False,lora=False,weights=p['weights'],runner=digest(Path(__file__)),reader=digest(Path('no_retrieval_inbox.py')),
        scoring=p['scoring'],method=METHOD,baseline='Original sealed ABC, mean 0.599239, no new model calls',
        exposure='One locked choice each. No training bank, target programs, reference, other test prediction or test score as input.',
        entry='Independent 128 fully scored with zero C/union timeouts and paired gain >=.01, paired lower bound >0. Report original additional metrics separately.',
        decision='All 500 cases, same OCCT, Norm arithmetic mean strictly >0.70. Include failures and timeout zeros. Also report exact RGB overlap and clean subset.',
        bootstrap=10000,seed=42)


def blind_check():
    p=read(FRESH/'summary.json')
    assert p['protocol']==RULING and p['seal']==digest(FRESH/'sealed.json')
    assert p['scores']==digest(FRESH/'paired.json') and p['n']==128 and not p['retrieval']
    assert p['scoring']==read(OUT/'protocol.json')['scoring']
    a=p['arms'][METHOD]
    d=a['vs_C']
    assert not a['timeouts'] and not p['arms']['C']['timeouts']
    assert d['delta']>=.01 and d['ci95'][0]>0
    return digest(FRESH/'summary.json')


def inputs():
    from no_retrieval_inbox import sealed
    from run_final500 import check_source,JUDGE
    check_source()
    p=read(ABC/'protocol.json')
    assert p['model']=='qwen4-35b' and p['n']==N and p['topology']=='A_mtp' and p['lora'] is False
    assert p['stages']==list('ABC') and p['policy']==digest(JUDGE) and p['metric']==NORM
    assert p['images_sha256']==digest(ABC/'images.jsonl') and p['excluded_ids_overlap']==0
    rows=lines(ABC/'images.jsonl')
    assert len(rows)==len({r['id'] for r in rows})==N
    for r in rows:
        assert set(r)=={'id','images'} and len(r['images'])==8
        assert all(Path(f).resolve()==ABC/'views'/f"{r['id']}_{j}.png" for j,f in enumerate(r['images']))
    seals={s:sealed(ABC,s,rows) for s in 'ABC'}
    assert all(seals.values())
    src=dict(n=N,rule=digest(OUT/'protocol.json'),entry=blind_check(),source=digest(ABC/'protocol.json'),
        stages={s:digest(ABC/s/'sealed.json') for s in 'ABC'},
        views={r['id']:[digest(Path(f)) for f in r['images']] for r in rows})
    pin(OUT/'input.json',src)
    return rows,seals


def deny_labels(event,args):
    if event!='open' or isinstance(args[0],int):return
    name=os.path.abspath(os.fsdecode(args[0]))
    if not name.startswith('/data/lzh/'):return
    if name.startswith(str(ABC)+'/'):
        rel=Path(name).relative_to(ABC)
        allowed=rel.parts[0] in {'views','A','B','C','protocol.json','images.jsonl','blind_protocol.json'}
    else:
        allowed=not any(k in name for k in ('/holdout/','/datasets/','/iteration2/','/sim_sft_v1/retrieval/',
                  '/p0_vllm_test500/','/cache/sim_sft_v1/','/rgb_train_v1/','/registered_20k/'))
    if not allowed or name.lower().endswith(('.step','.stp','.stl','.parquet')):
        raise PermissionError('Reference or example access during reconstruction')


def predict():
    sys.addaudithook(deny_labels)
    from no_retrieval_fit64 import predict as fine
    import no_retrieval_prospective as flow
    from evo_search import Search
    log('verify_inputs',n=0)
    rows,seals=inputs()
    log('fields',n=0)
    h=digest(OUT/'input.json')
    lo,_,w0=flow.mass.hints(rows)
    hi,w1=fine(rows)
    assert read(OUT/'protocol.json')['weights']==[w0,w1]
    for x,n in ((lo,32),(hi,64)):assert x.shape==(N,n,n,n) and np.isfinite(x).all()
    flow.PRE=ABC
    flow.STAGES=tuple('ABC')
    flow.ARMS=(*flow.STAGES,'anchored',METHOD)
    flow.mass.OUT=OUT
    worker=flow.mass.sandbox()
    judge=read(flow.driver.JUDGE)
    search=Search(SimpleNamespace(model=flow.driver.MODEL,run=OUT),judge['weights'],judge['tau_sil'])
    search.render_cache=search.render_cache/OUT.name
    def one(j):
        r=rows[j]
        i=r['id']
        f=OUT/'blind'/(i+'.json')
        if not f.exists():
            codes,pick,status=flow.solutions(search,worker,r,seals,lo[j],hi[j])
            v=codes[METHOD]
            pin(f,dict(id=i,inputs=h,base=sha(codes['C']),status=status,
                       source=pick.get(METHOD),code=v,sha=sha(v)))
        rec=read(f)
        assert rec['inputs']==h and rec['id']==i and rec['base']==sha(seals['C'][i]['code'] or '')
        assert rec['sha']==sha(rec['code'])
        return i,digest(f)
    done={}
    with ThreadPoolExecutor(16) as pool:
        for job in as_completed([pool.submit(one,j) for j in range(N)]):
            i,a=job.result()
            done[i]=a
            log('predict',n=len(done),total=N)
    assert len(done)==N
    pin(OUT/'sealed.json',dict(rows=done,inputs=h,protocol=digest(OUT/'protocol.json')))

def train_collisions(rows):
    """Audit only after sealing. Compare hashes; no program, XYZ feature or index search."""
    import iter2_index as ix
    p=NR/'material32_v2/protocol.json'
    assert digest(p)=='252b86b76ae4ce57bab81d41713947c0c107883087ba85182664e931d7b29cbc'
    cfg=read(p)
    index=SIM/'retrieval/pool20k.jsonl'
    split=RUN/'iteration2/learned_material_v2/split.json'
    assert digest(split)==cfg['split'] and digest(index)==cfg['dataset']
    q=NR/'material64_v1'
    assert digest(q/'dataset.json')=='0cb0e9dd821c8d1afa0a4528a68846c7b190dba6dc459e9c1376963de35e62ae'
    assert digest(q/'indices.json')==read(q/'dataset.json')['indices']
    assert digest(q/'dataset_protocol.json')==read(q/'dataset.json')['protocol']
    big=read(q/'dataset_protocol.json')
    assert big['source']==digest(split) and big['index']==digest(index)
    train=read(split)['train']
    ids=lines(index)
    members={ids[k]['id'] for k in train}
    assert len(members)==len(train)==9256 and set(read(q/'indices.json')['train'])<=set(range(len(train)))
    assert not members.intersection(r['id'] for r in rows)
    hashes={}
    for entry in read(ix.ROOT/'index.json'):
        f=ix.path(entry['shard'])
        assert digest(f)==entry['sha']
        with np.load(f,allow_pickle=False) as data:
            hashes.update((k,h) for k,h in zip(data['ids'].tolist(),data['keys'].tolist()) if k in members)
    assert set(hashes)==members
    pixel=set(hashes.values())
    return {r['id'] for r in rows if ix.query(r)[1] in pixel}


def summarize(pairs,ids):
    n=len(ids)
    assert n>0
    idx=np.random.default_rng(42).integers(n,size=(10000,n))
    table={}
    def col(a,k):
        return np.array([pairs[i][a][k] for i in ids],float)
    for arm in ('C',METHOD):
        v=col(arm,NORM)
        table[arm]=dict(**{k:float(col(arm,k).mean()) for k in FIELDS},
            single=int(col(arm,'valid_single').sum()),timeouts=int(col(arm,'timeout').sum()),
            count70=int((v>=.70).sum()),ci95=np.quantile(v[idx].mean(1),[.025,.975]).tolist())
    a,b=col('C',NORM),col(METHOD,NORM)
    d=b-a
    return dict(n=n,arms=table,observed_above_target=bool(b.mean()>.70),delta=float(d.mean()),
           ci95=np.quantile(d[idx].mean(1),[.025,.975]).tolist(),gain=int((d>1e-6).sum()),
           hurt=int((d< -1e-6).sum()),high_hurt=int(((a>=.78)&(d<-.08)).sum()))


def score():
    assert rule()==read(OUT/'protocol.json')
    manifest=read(OUT/'sealed.json')
    assert manifest['protocol']==digest(OUT/'protocol.json') and manifest['inputs']==digest(OUT/'input.json')
    rows,seals=inputs()
    assert set(manifest['rows'])==set(seals['C'])
    signed={}
    for i,h in manifest['rows'].items():
        f=OUT/'blind'/(i+'.json')
        assert digest(f)==h
        r=read(f)
        assert r['id']==i and r['inputs']==manifest['inputs']
        assert r['base']==sha(seals['C'][i]['code'] or '') and r['sha']==sha(r['code'])
        signed[i]=r
    log('audit',n=0)
    from score_final500 import p1,valid_metric
    from compare_final500 import load_pairs
    fp=''.join(digest(p1.LEGACY/k) for k in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==read(OUT/'protocol.json')['scoring']
    protocol=read(ABC/'protocol.json')
    prior=read(ABC/'metrics.json')
    assert prior['scoring_implementation']==fp and prior['geometry_on_all_500']
    load_pairs(protocol,prior)
    refs=lines(ABC/'refs.jsonl')
    assert len(refs)==N and {r['id'] for r in refs}==set(signed)
    inputs_locked=read(OUT/'input.json')
    ref_map={q['id']:q['step_sha256'] for q in refs}
    overlap={q['id']:bool(q['in_5k_test200']) for q in lines(ABC/'baseline.jsonl')}
    assets=[[q['id'],inputs_locked['views'][q['id']],ref_map[q['id']],overlap[q['id']]] for q in rows]
    assert p1.p.digest_json(assets)==protocol['assets']
    duplicate=train_collisions(rows)
    def one(ref):
        i=ref['id']
        p=Path(ref['step_path']).resolve()
        assert p==Path('/data/lzh/holdout/steps')/(i+'.step')
        raw=p.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==ref['step_sha256']
        old=read(ABC/'scores'/(i+'.json'))
        assert old['code_sha256']==signed[i]['base'] and valid_metric(old)
        if signed[i]['sha']==signed[i]['base'] and not old['scoring_timeout']:
            new=old
        else:
            key=sha(ref['step_sha256']+fp+signed[i]['code'])
            dest=OUT/'scores'/(key+'.json')
            if not dest.exists():
                code='```python\n'+signed[i]['code']+'\n```'
                m=p1.transport.metric(p1.runtime,p1.bridge,code,base64.b64encode(raw).decode())
                assert valid_metric(m)
                pin(dest,m)
            new=read(dest)
            assert valid_metric(new)
        def cols(m):return dict(**{k:m[k] for k in FIELDS},timeout=m.get('status')=='scoring_timeout')
        return i,{'C':cols(old),METHOD:cols(new)}
    pairs={}
    with ThreadPoolExecutor(14) as pool:
        for job in as_completed([pool.submit(one,r) for r in refs]):
            i,y=job.result()
            pairs[i]=y
            log('score',n=len(pairs),total=N)
    assert len(pairs)==N and digest(OUT/'protocol.json')==manifest['protocol']
    assert read(OUT/'sealed.json')==manifest
    pin(OUT/'paired.json',pairs)
    table=summarize(pairs,sorted(pairs))
    assert abs(table['arms']['C'][NORM]-.599239)<1e-6
    clean=sorted(set(pairs)-duplicate)
    pin(OUT/'summary.json',dict(**table,method=METHOD,protocol=manifest['protocol'],seal=digest(OUT/'sealed.json'),
        scoring=fp,scores=digest(OUT/'paired.json'),retrieval=False,training_id_overlap=0,
        exact_view_duplicates=len(duplicate),without_exact_rgb=summarize(pairs,clean) if duplicate and clean else None,
        changed=sum(x['base']!=x['sha'] for x in signed.values()),
        fallback=sum(x['status']!='ok' for x in signed.values())))
    log('complete',n=N)


if __name__=='__main__':
    assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
    os.umask(0o077)
    OUT.mkdir(parents=True,exist_ok=True)
    if sys.argv[1:]==['score']:
        score()
    elif sys.argv[1:]==['freeze']:
        pin(OUT/'protocol.json',rule())
    else:
        assert len(sys.argv)==1 and rule()==read(OUT/'protocol.json')
        with (OUT/'driver.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:
                blind_check()
                if not (OUT/'sealed.json').exists():predict()
                if not (OUT/'summary.json').exists():
                    subprocess.run([sys.executable,'-Bu',str(Path(__file__).resolve()),'score'],check=True)
            except Exception as ex:
                log('attention_required',error=type(ex).__name__)
                raise

"""Re-evaluate only existing topology refusals. Keep the original choices and scores elsewhere."""
import os,fcntl,base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import cv2
from bench_manifest import read,lines,digest,RUN,SIM,MAN
from iter2_joint import pin,sha,NORM,RAW,SCALE,FIELDS
from iter9_selective import summary
import iter28_pilot as library
import iter29_dev as dev
from iter30_circles import build

OUT=RUN/'iteration2/prism_circle'
TRAIN,DEV=library.OUT,dev.OUT


def rejected(folder,proof):
    assert digest(folder/'report.json')==proof
    r=read(folder/'report.json')
    assert digest(folder/'sealed.json')==r['seal'] and digest(folder/'protocol.json')==r['protocol']
    cfg=read(folder/'protocol.json')
    for p,x in (cfg.get('scripts') or cfg['files']).items():assert digest(Path(p))==x
    ids=[]
    for i,h in read(folder/'sealed.json')['rows'].items():
        p=folder/'blind'/(i+'.json')
        assert digest(p)==h
        if read(p)['status']=='topology':ids.append(i)
    return sorted(ids)


def run():
    train=rejected(TRAIN,'8110ba5695c5781c5cd5d0dc3b298d815cf3ec65d97ce151b6c430686a08a675')
    cases=rejected(DEV,'e79f5472945ac716888f06b38ee6cc7dbe953bbf05146b3e9dc33a8c4f5ba43e')
    assert len(train)==18 and len(cases)==8
    pin(OUT/'protocol.json',dict(change='retry topology refusals only with exact circle separation',
        parents=[digest(d/'report.json') for d in (TRAIN,DEV)],code=digest(Path(__file__)),build=digest(Path('iter30_circles.py')),
        gate=read(DEV/'protocol.json')['gate']))
    # Process-local substitution only. Both earlier programs and folders remain frozen.
    library.build=dev.build=build
    library.OUT=dev.cp.OUT=OUT
    rows=lines(library.POOL)
    sample=read(library.PREV/'sample.json')
    est=read(library.PREV/'predictions.json')
    images,source,mine,group,proof=dev.inputs()
    bridge=dev.cp.sandbox()
    def generate(i):
        file=OUT/'blind'/(i+'.json')
        if not file.exists():
            if i in train:
                paths=rows[int(i)]['images']
                assert [digest(Path(f)) for f in paths]==sample['hashes'][i]
                pred=library.propose(np.stack([cv2.imread(p,0) for p in paths]),est[i])
            else:
                binding=read(DEV/'blind'/(i+'.json'))['bind']
                assert binding['current']==sha(source[i]) and binding['views']==[digest(Path(p)) for p in images[i]['images']]
                pred=dev.propose(bridge,images[i],source[i])
            pin(file,pred)
        return i,read(file)
    with ThreadPoolExecutor(4) as pool:trials=dict(pool.map(generate,train+cases))
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),rows={i:digest(OUT/'blind'/(i+'.json')) for i in trials}))
    from score_stage import p1
    fp=''.join(digest(p1.LEGACY/j) for j in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==read(TRAIN/'report.json')['scoring']==read(DEV/'report.json')['scoring']
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    refs.update({r['id']:r for r in lines(SIM/'phase1_cases.jsonl') if r['split']=='dev_mine'})
    assert digest(DEV/'paired.json')==read(DEV/'report.json')['pairs']
    pairs=read(DEV/'paired.json')
    def score(i):
        t=trials[i]
        if i in train:return library.score(p1,i,rows[int(i)],t,fp)
        assert t['sha']==sha(t['code'])
        src=Path(refs[i]['step_path'])
        assert digest(src)==refs[i]['step_sha256']
        dest=OUT/'scores'/(i+'.json')
        if not dest.exists():
            raw='```python\n'+t['code']+'\n```'
            m=p1.transport.metric(p1.runtime,p1.bridge,raw,base64.b64encode(src.read_bytes()).decode())
            pin(dest,dict(**{k:m[k] for k in FIELDS},timeout=m.get('status')=='scoring_timeout'))
        return i,read(dest)
    jobs=[i for i,t in trials.items() if t['status'] in ('accepted','usable')]
    with ThreadPoolExecutor(3) as pool:scores=dict(pool.map(score,jobs))
    def training(g):
        ids=[str(i) for i,_ in sample['groups'][g] if str(i) in scores]
        return dict(added=len(ids),valid=sum(scores[i]['single'] for i in ids),
                    norm=float(np.mean([scores[i]['norm'] for i in ids])) if ids else None)
    for i in cases:
        if i not in scores:continue
        v=scores[i]
        if trials[i]['selected']:pairs[i]['new']=v
        if v['valid_single'] and v[NORM]>pairs[i]['oracle'][NORM]:pairs[i]['oracle']=v
    pin(OUT/'paired.json',pairs)
    def check(ids):
        def col(a,k):return np.array([pairs[i][a][k] for i in ids],float)
        t={k:summary(col('base',k),col('new',k)) for k in FIELDS}
        ok=t[NORM]['delta']>=.01 and t[NORM]['ci95'][0]>0 and all(t[k]['delta']>=0 for k in [RAW,SCALE,'valid_single'])
        return dict(n=len(ids),added=sum(i in scores for i in ids),adopted=sum(bool(trials[i].get('selected')) for i in ids if i in trials),
                    metrics=t,oracle=summary(col('base',NORM),col('oracle',NORM)),passed=bool(ok))
    a,b=check(group),check(mine)
    timeouts=sum(v['timeout'] for v in scores.values())
    pin(OUT/'report.json',dict(status='completed',train=training('prism'),complex=training('complex'),dev=a,mine=b,
        outcomes=dict(Counter(v['status'] for v in trials.values())),timeouts=timeouts,passed=a['passed'] and b['passed'] and not timeouts,
        seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json'),scoring=fp,protocol=digest(OUT/'protocol.json')))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()

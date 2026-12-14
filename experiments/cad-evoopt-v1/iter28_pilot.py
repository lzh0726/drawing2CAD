"""Training-library only. Keep phase 27's exact population and seal choices before scoring."""
import fcntl,os,time,base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import cv2
from bench_manifest import RUN,lines,read,digest,publish
from iter2_joint import pin,sha,NORM,SCALE,BASE
from iter5_voxel import POOL
from iter27_pilot import OUT as PREV
from iter28_section import extract
from iter28_gate import accept,verify
from iter28_prism import build

OUT=PREV.parent/'prism_train'
PREVIOUS='3e57c4a6efdada03450929b5f64196a61a2c1e7c150ca931f99f719ea50c177d'
cv2.setNumThreads(1)


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def propose(gray,p):
    original=p['confidence']>=.35
    if not original:return dict(status='abstain')
    r=extract(gray,p)
    q=verify(gray,r) if r else None
    if not accept(q):return dict(status='reprojection',checks=q)
    m,a,h=r['mask'],r['axis'],r['half_px']
    # Match the center of the recovered silhouette envelope. The unit is arbitrary.
    center=np.insert(np.array([(x.min()+x.max())/2-192 for x in np.where(m)[::-1]]),a,0.)
    code=build(m,a,h,scale=.25,center=-.25*center)
    if not code:return dict(status='topology',checks=q)
    return dict(status='accepted',checks=q,axis=a,ratio=p['ratio']*h/p['half_px'],program=code,sha=sha(code))


def score(p1,i,source,record,fp):
    path=OUT/'scores'/(i+'.json')
    ref=Path(source['step_path']).resolve()
    assert ref.is_relative_to('/data/lzh/cache/sim_sft_v1/pool_assets') and digest(ref)==source['step_sha256']
    key=sha(record['sha']+source['step_sha256']+fp)
    if not path.is_file():
        raw='\x60\x60\x60python\n'+record['program']+'\n\x60\x60\x60'
        m=p1.transport.metric(p1.runtime,p1.bridge,raw,base64.b64encode(ref.read_bytes()).decode())
        pin(path,dict(key=key,single=bool(m['valid_single']),norm=m[NORM],scale=m[SCALE],timeout=m.get('status')=='scoring_timeout'))
    r=read(path)
    assert r['key']==key
    return i,r


def run():
    assert digest(PREV/'report.json')==PREVIOUS and digest(PREV/'sealed.json')==read(PREV/'report.json')['seal']
    assert all(digest(PREV/(k+'.json'))==v for k,v in read(PREV/'sealed.json').items())
    assert digest(POOL)==read(PREV/'protocol.json')['source']
    files=['iter28_pilot.py','iter28_section.py','iter28_prism.py','iter28_gate.py','iter27_planes.py','camera_symmetry.py']
    pin(OUT/'protocol.json',dict(files={f:digest(Path(f)) for f in files},source=PREVIOUS,
        scope='same 64 positive and 64 complex training parts as round 27; scale 0.25 units/pixel; diagnostic only',
        gate='>=32 correct, >=90% correct axis if prism, median error <=5%, <=6 negatives, >=90% accepted valid, mean Norm >=.80 on accepted positives, no timeouts'))
    sample=read(PREV/'sample.json')
    images=sample['hashes']
    rows=lines(POOL)
    predictions=read(PREV/'predictions.json')
    assert len(images)==128 and predictions.keys()==images.keys()
    def one(i):
        path=OUT/'blind'/(i+'.json')
        paths=rows[int(i)]['images']
        assert [digest(Path(p)) for p in paths]==images[i]
        if not path.exists():
            gray=np.stack([cv2.imread(f,cv2.IMREAD_GRAYSCALE) for f in paths])
            pin(path,propose(gray,predictions[i]))
        r=read(path)
        if r['status']=='accepted':assert r['sha']==sha(r['program']) and accept(r['checks'])
        return i,r
    state('blind')
    records={}
    with ThreadPoolExecutor(2) as pool:
        for i,r in pool.map(one,sorted(images)):
            records[i]=r
            if len(records)%8==0:state('blind',len(records))
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),rows={i:digest(OUT/'blind'/(i+'.json')) for i in images}))
    from score_stage import p1
    fp=''.join(digest(p1.LEGACY/j) for j in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==read(BASE/'metrics/C.json')['scoring_implementation']
    jobs=[i for i,r in records.items() if r['status']=='accepted']
    results={}
    state('occt')
    with ThreadPoolExecutor(3) as pool:
        for i,r in pool.map(lambda i:score(p1,i,rows[int(i)],records[i],fp),jobs):
            results[i]=r
            state('occt',len(results))
    def mean(v):return float(np.mean(v)) if v else None
    def rate(group):
        truth={str(i):v for i,v in sample['groups'][group]}
        assert len(truth)==64
        subset=[i for i in truth if i in results]
        hit=[i for i in subset if records[i]['axis']==truth[i]['axis']]
        def errors(data):
            values=[abs(data[i]['ratio']/truth[i]['ratios'][truth[i]['axis']]-1) for i in hit]
            return dict(median=float(np.median(values)),within5=sum(x<=.05 for x in values)) if values else {}
        return dict(outcomes=dict(Counter(records[i]['status'] for i in truth)),accepted=len(subset),correct=len(hit),
            old=errors(predictions),new=errors(records),valid_single=sum(results[i]['single'] for i in subset),
            norm=mean([results[i]['norm'] for i in subset]),scale=mean([results[i]['scale'] for i in subset]))
    pos,neg=rate('prism'),rate('complex')
    timeouts=sum(r['timeout'] for r in results.values())
    ok=pos['correct']>=32 and pos['correct']>=.9*pos['accepted'] and pos['new']['median']<=.05 and neg['accepted']<=6
    ok=ok and pos['valid_single']+neg['valid_single']>=.9*len(results) and pos['norm']>=.80 and not timeouts
    pin(OUT/'report.json',dict(status='completed',n=len(images),prism=pos,complex=neg,passed=bool(ok),timeouts=timeouts,
        protocol=digest(OUT/'protocol.json'),seal=digest(OUT/'sealed.json'),scoring=fp))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            run()
            state('completed',128)
        except Exception:
            state('attention_required')
            raise

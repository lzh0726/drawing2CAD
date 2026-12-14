"""Two precommitted development arms. Never read validation or test cases."""
import base64,os,fcntl,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from bench_manifest import read,digest,publish,lines,RUN,SIM,MAN
from iter2_joint import pin,sha,NORM,BASE,FIELDS,SCALE,RAW
from iter2_bank import cp,visual,training_code
from iter11_occt import choose
from iter9_selective import summary
from iter25_cut_screen import programs
from iter27_planes import estimate
from iter28_section import extract
from iter28_gate import accept,verify
from iter28_prism import build
from iter18_mine import ORIG,OUT as MINE

I=RUN/'iteration2'
DEV=I/'pose_agreement_dev'
TRAIN=I/'prism_train'
OUT=I/'prism_dev'
cv2.setNumThreads(1)


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def inputs():
    dev,proof=programs()
    assert digest(MAN/'image_dev.jsonl')==read(I/'render_dev/protocol.json')['queries']
    images={r['id']:r for r in lines(MAN/'image_dev.jsonl')}
    source={i:c for i,_,c in dev}
    assert source.keys()==images.keys() and len(images)==60
    assert digest(MINE/'report.json')=='36aab1f2697779a7f5b2778f5e22df9225fa63fabfa9f57aa766a8e2afad01c0'
    r=read(MINE/'report.json')
    assert digest(MINE/'sealed.json')==r['seal'] and digest(MINE/'protocol.json')==r['protocol']
    assert read(MINE/'protocol.json')['queries']==digest(SIM/'phase1_cases.jsonl')
    extra={r['id']:dict(id=r['id'],images=r['images']) for r in lines(SIM/'phase1_cases.jsonl') if r['split']=='dev_mine'}
    assert len(extra)==200 and source.keys().isdisjoint(extra)
    images.update(extra)
    old=read(ORIG/'admitted.json')['neighbors']
    prior={k['id']:k['sha'] for k in read(ORIG/'sealed.json')}
    assert read(ORIG/'report.json')['seal']==digest(ORIG/'sealed.json')==read(MINE/'protocol.json')['sources'][0]
    for t in read(MINE/'sealed.json')['rows']:
        i=t['id']
        path=MINE/'blind'/(i+'.json')
        assert digest(path)==t['sha'] and i in extra
        item=read(path)
        k=item['plans']['combined']
        if k=='rotated':
            c=item['answer']['code']
            assert sha(c)==item['answer']['sha']
        else:
            p=ORIG/'blind'/(i+'.json')
            assert digest(p)==prior[i]
            c=training_code(old[i][k])
            assert sha(c)==read(p)['candidates'][k]['sha']
        source[i]=c
    assert images.keys()==source.keys() and len(source)==260
    return images,source,sorted(extra),sorted(i for i,_,_ in dev),proof


class Capture:
    def __init__(self,bridge):
        self.bridge=bridge
        self.OCCTCandidateError=bridge.OCCTCandidateError
    def sandbox_run(self,*a,**kw):
        r=self.bridge.sandbox_run(*a,**kw)
        self.meta=r.get('report',{})
        return r


def propose(bridge,img,program):
    gray=np.stack([cv2.imread(p,cv2.IMREAD_GRAYSCALE) for p in img['images']])
    est=estimate(gray)
    r=extract(gray,est)
    if r is None:return dict(status='abstain')
    q=verify(gray,r)
    if not accept(q):return dict(status='reprojection')
    mask,a,h=r['mask'],r['axis'],r['half_px']
    provisional=build(mask,a,h,scale=.25)
    if not provisional:return dict(status='topology')
    cap=Capture(bridge)
    before=visual(cap,img,program)
    if not before['ok']:return dict(status='incumbent_unstable')
    old=cap.meta
    try:
        tmp=bridge.sandbox_run(dict(exec_render=True,code=provisional,render_views=False,
            audit_projection=True,cand_timeout=90),timeout=130)
    except bridge.OCCTCandidateError:return dict(status='invalid')
    if not tmp.get('ok') or not tmp['report']['valid_single']:return dict(status='invalid')
    pred=tmp['report']
    ratio=np.max(np.array(old['boxes'])[:,2:])/np.max(np.array(pred['boxes'])[:,2:])
    dim=np.array(old['dimensions'])
    center=np.array(old['center'])
    anchor=np.rint(2.*center/dim)*.5
    fixed=(abs(anchor)<=.5)&(abs(center/dim-anchor)<1.e-5)
    desired=np.where(fixed,np.array(pred['dimensions'])*ratio*anchor,center)
    origin=desired-ratio*np.array(pred['center'])
    code=build(mask,a,h,scale=float(.25*ratio),center=origin)
    if not code:return dict(status='topology')
    current=visual(cap,img,code)
    if not current['ok']:return dict(status='invalid')
    if not np.allclose(cap.meta['center'],desired,rtol=1.e-5,atol=1.e-5*max(dim)):return dict(status='datum')
    return dict(status='usable',code=code,sha=sha(code),before=before,after=current,
        selected=choose(before,{'new':current})=='new',checks=q,axis=a)


def run():
    assert digest(TRAIN/'report.json')=='8110ba5695c5781c5cd5d0dc3b298d815cf3ec65d97ce151b6c430686a08a675'
    prior=read(TRAIN/'report.json')
    assert prior['passed'] and not prior['timeouts'] and prior['n']==128
    for key in ('protocol','seal'):
        assert digest(TRAIN/('sealed.json' if key=='seal' else 'protocol.json'))==prior[key]
    assert all(digest(Path(k))==v for k,v in read(TRAIN/'protocol.json')['files'].items())
    images,source,mine,dev,proof=inputs()
    names=['iter29_dev.py','iter25_cut_screen.py','iter2_bank.py','iter11_occt.py','iter28_section.py',
           'iter28_gate.py','iter28_prism.py','iter27_planes.py','center_probe.py','iter2_rank.py','iter2_wire.py']
    pin(OUT/'protocol.json',dict(scripts={p:digest(Path(p)) for p in names},train=digest(TRAIN/'report.json'),
        dev=proof,mine=digest(MINE/'report.json'),rule='Image-only, match incumbent common span and axis datum. Registered silhouette >= old-.015, combined > old+.010. Otherwise keep incumbent.',
        gate='Both Dev60 and retrieval Mine200: Norm gain >=.01, CI low >0, no decline in Raw Scale validity, no timeouts. No test entry.'))
    cp.OUT=OUT
    bridge=cp.sandbox()
    def one(i):
        src=source[i]
        path=OUT/'blind'/(i+'.json')
        binding=dict(current=sha(src),views=[digest(Path(p)) for p in images[i]['images']],protocol=digest(OUT/'protocol.json'))
        if not path.exists():pin(path,dict(bind=binding,**propose(bridge,images[i],src)))
        record=read(path)
        assert record['bind']==binding
        if record['status']=='usable':
            assert record['before']['sha']==sha(src) and record['after']['sha']==record['sha']==sha(record['code'])
            assert record['selected']==(choose(record['before'],{'new':record['after']})=='new')
        return i,record
    trials={}
    state('blind')
    with ThreadPoolExecutor(4) as pool:
        for i,r in pool.map(one,dev+mine):
            trials[i]=r
            if len(trials)%8==0:state('blind',len(trials))
    assert len(trials)==260
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),rows={i:digest(OUT/'blind'/(i+'.json')) for i in trials}))
    from score_stage import p1
    fp=''.join(digest(p1.LEGACY/j) for j in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==prior['scoring']==read(BASE/'metrics/C.json')['scoring_implementation']
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    refs.update({r['id']:r for r in lines(SIM/'phase1_cases.jsonl') if r['split']=='dev_mine'})
    assert refs.keys()==trials.keys()
    old={}
    for folder,ids,level in [(DEV,dev,.6955266195398547),(MINE,mine,.70999)]:
        report=read(folder/'report.json')
        assert report['pairs']==digest(folder/'paired.json') and report['scoring']==fp and not report['timeouts']
        pairs=read(folder/'paired.json')
        assert sorted(pairs)==ids
        old.update({i:v['combined'] for i,v in pairs.items()})
        assert abs(np.mean([old[i][NORM] for i in ids])-level)<.00001
    def score(i):
        ref,code=refs[i],trials[i]['code']
        dest=OUT/'scores'/(sha(ref['step_sha256']+fp+code)+'.json')
        if not dest.exists():
            src=Path(ref['step_path'])
            assert digest(src)==ref['step_sha256']
            m=p1.transport.metric(p1.runtime,p1.bridge,'\x60\x60\x60python\n'+code+'\n\x60\x60\x60',base64.b64encode(src.read_bytes()).decode())
            pin(dest,dict(**{f:m[f] for f in FIELDS},timeout=m.get('status')=='scoring_timeout'))
        return i,read(dest)
    jobs=[i for i,r in trials.items() if r['status']=='usable']
    scores={}
    state('occt')
    with ThreadPoolExecutor(4) as pool:
        for i,m in pool.map(score,jobs):
            scores[i]=m
            state('occt',len(scores))
    cases={}
    for i,b in old.items():
        after=scores.get(i,b)
        cases[i]=dict(base=b,new=after if trials[i].get('selected') else b,
            oracle=after if after['valid_single'] and after[NORM]>b[NORM] else b)
    pin(OUT/'paired.json',cases)
    def group(ids):
        def column(arm,f):return np.array([cases[i][arm][f] for i in ids],float)
        metrics={k:{f:summary(column('base',f),column(k,f)) for f in FIELDS} for k in ('new','oracle')}
        timeouts=sum(scores[i]['timeout'] for i in ids if i in scores)
        t=metrics['new']
        ok=not timeouts and t[NORM]['delta']>=.01 and t[NORM]['ci95'][0]>0 and all(t[f]['delta']>=0 for f in [RAW,SCALE,'valid_single'])
        return dict(n=len(ids),passed=bool(ok),metrics=metrics,timeouts=timeouts,
            outcomes=dict(Counter(trials[i]['status'] for i in ids)),changed=sum(bool(trials[i].get('selected')) for i in ids))
    a,b=group(dev),group(mine)
    pin(OUT/'report.json',dict(status='completed',n=len(cases),dev=a,mine=b,passed=a['passed'] and b['passed'],
        seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json'),protocol=digest(OUT/'protocol.json'),scoring=fp))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            run()
            state('completed',260)
        except Exception:
            state('attention_required')
            raise

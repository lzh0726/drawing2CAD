"""Scale the verified train-only bank. Fix the ranking, then unblind paired OCCT outcomes."""
import base64
import fcntl
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from bench_manifest import MAN, RUN, read, publish, lines, digest
import iter2_joint as fit
from iter2_joint import BASE, FIELDS, NORM, pin, sha
from iter2_library import admit, training_code, ix
from iter2_rank import cp, registered
from iter2_wire import wire_score

I=RUN/'iteration2'
OUT=I/'bank80'
GATE=dict(min_gain=.045,min_vs20k=.005,raw_min=0,scale_min=0,valid_single=1,timeout=0)


def visual(bridge,img,code):
    try:
        m=bridge.sandbox_run(dict(exec_render=True,code=code,render_views=True,audit_projection=True,cand_timeout=90),timeout=135)
    except bridge.OCCTCandidateError:
        return dict(ok=False,sha=sha(code))
    if not m.get('ok') or not m['report']['valid_single']:
        return dict(ok=False,sha=sha(code))
    pictures=[base64.b64decode(v) for v in m['pngs_b64']]
    boxes=m['report']['boxes']
    reg=registered(img['images'],pictures,boxes)['reg']
    wire=wire_score(img['images'],pictures,boxes)
    return dict(ok=True,sha=sha(code),reg=reg,wire=wire,value=.4*reg+.6*wire)


def select(d,keys):
    ref=d['base']
    ok=[k for k in keys if d[k]['ok'] and d[k]['value']>ref['value']+.01 and d[k]['reg']>=ref['reg']-.015]
    return max(ok,key=lambda k:d[k]['value']) if ok else 'base'


def prepare(split,folder):
    data=lines(MAN/('image_'+split+'.jsonl'))
    assert len(data)==len({r['id'] for r in data})==60
    short=admit(data,folder)
    base={r['id']:r for r in read(BASE/'C/sealed.json')['rows']}
    if split=='dev':
        coupled=I/'joint_after_B/dev'
        old={r['id']:r for r in read(I/'transfer/sealed.json')}
        assert read(I/'transfer/report.json')['provenance']==digest(I/'transfer/sealed.json')
    else:
        fit.OUT=OUT/'independent_joint'
        coupled=fit.OUT/split
        if not (coupled/'sealed.json').exists():
            state(split,'new_joint_candidates')
            fit.predict(split)
        old={}
    manifest={r['id']:r['sha'] for r in read(coupled/'sealed.json')}
    bridge=cp.sandbox()
    state(split,'blind_select')
    def render(row):
        sid=row['id']
        file=folder/'blind'/(sid+'.json')
        if file.exists():return read(file)
        src=coupled/'blind'/(sid+'.json')
        assert digest(src)==manifest[sid]
        proposals=dict(base=base[sid]['code'],joint=read(src)['code'])
        proposals.update({f'neighbor{k}':training_code(a) for k,a in enumerate(short[sid])})
        prior={v['sha']:v for v in old.get(sid,{}).get('metrics',{}).values()}
        values={k:prior.get(sha(code)) or visual(bridge,row,code) for k,code in proposals.items()}
        assert values['base']['ok'] and values['joint']['ok']
        others=list(proposals)[2:]
        result=dict(id=sid,visual=values,one=select(values,['joint']+others[:1]),three=select(values,['joint']+others),
                    transfer=select(values,others),codes=proposals)
        publish(file,result)
        return result
    with ThreadPoolExecutor(max_workers=16) as ex:
        blind=list(ex.map(render,data))
    pin(folder/'sealed.json',[dict(id=r['id'],sha=digest(folder/'blind'/(r['id']+'.json'))) for r in blind])


def assess(split,folder):
    from score_stage import p1
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    entries=read(folder/'sealed.json')
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']==split}
    assert len(entries)==len(refs)==60 and set(refs)=={r['id'] for r in entries}
    baseline={r['id']:r for r in read(BASE/'metrics/C_cases.json') if r['id'] in refs}
    fp=''.join(digest(p1.LEGACY/q) for q in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==read(BASE/'metrics/C.json')['scoring_implementation']
    methods=['base','three']
    cache={}
    if split=='dev':
        methods+=['one','transfer','oracle']
        cached={r['id']:r for r in read(I/'transfer/sealed.json')}
        for r in read(I/'joint_after_B/dev/metrics.json'):
            sid=r['id']
            cache[sid,r['code_sha256']]=r
            cache[sid,cached[sid]['metrics']['nearest']['sha']]=read(I/'transfer/scores'/(sid+'.json'))
    def measure(task):
        sid,code=task
        key=sha(code)
        if (sid,key) in cache:return cache[sid,key]
        if key==baseline[sid]['code_sha256']:return baseline[sid]
        ref=refs[sid]
        path=folder/'scores'/(sha(ref['step_sha256']+fp+code)+'.json')
        if not path.exists():
            target=Path(ref['step_path'])
            assert digest(target)==ref['step_sha256']
            r=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',base64.b64encode(target.read_bytes()).decode())
            publish(path,dict(**{k:r[k] for k in FIELDS},timeout=r.get('status')=='scoring_timeout'))
        return read(path)
    byid={}
    tasks={}
    for r in entries:
        sid=r['id']
        src=folder/'blind'/(sid+'.json')
        assert digest(src)==r['sha']
        blind=read(src)
        assert blind['id']==sid and blind['visual']['base']['sha']==baseline[sid]['code_sha256']
        byid[sid]=blind
        for name,code in blind['codes'].items():
            assert sha(code)==blind['visual'][name]['sha']
            if not blind['visual'][name]['ok']:continue
            if split=='val' and name not in ('base',blind['three']):continue
            tasks[(sid,name)]=(sid,code)
    with ThreadPoolExecutor(max_workers=14) as ex:
        results=dict(zip(tasks,ex.map(measure,tasks.values())))
    ids=sorted(byid)
    idx=np.random.default_rng(42).integers(60,size=(10000,60))
    comparisons={}
    for method in methods:
        def arm(i):
            if method=='oracle':
                return max((k for j,k in results if j==i),key=lambda k:results[i,k][NORM])
            return byid[i].get(method,method)
        choices=[arm(i) for i in ids]
        scores=[results[i,k] for i,k in zip(ids,choices)]
        assert all(0<=s[NORM]<=1.000001 for s in scores)
        d=np.array([s[NORM]-baseline[i][NORM] for i,s in zip(ids,scores)])
        comparisons[method]=dict(mean={k:float(np.mean([s[k] for s in scores])) for k in FIELDS},
            count={k:choices.count(k) for k in sorted(set(choices))},gain=int(sum(d>1e-6)),hurt=int(sum(d< -1e-6)),
            delta=float(d.mean()),ci95=np.quantile(d[idx].mean(1),[.025,.975]).tolist(),
            timeouts=sum(bool(s.get('timeout',s.get('scoring_timeout'))) for s in scores))
    pin(folder/'paired.json',[dict(id=i,arm=byid[i]['three'],metrics={k:{f:s[f] for f in FIELDS}
                          for (j,k),s in results.items() if j==i}) for i in ids])
    new,old=comparisons['three'],comparisons['base']['mean']
    accepted=(new['delta']>=GATE['min_gain'] and new['mean']['valid_single']==1 and not new['timeouts']
              and new['mean']['iou_raw']>=old['iou_raw'] and new['mean']['iou_scale_aligned']>=old['iou_scale_aligned'])
    if split=='dev':
        previous=read(I/'transfer/report.json')['methods']['combined']['mean'][NORM]
        accepted=accepted and new['mean'][NORM]-previous>=GATE['min_vs20k']
    admitted=read(folder/'admitted.json')
    publish(folder/'report.json',dict(n=60,split=split,methods=comparisons,pass_gate=accepted,
           exact_excluded=admitted['exact_matches_excluded'],train_checks=admitted['verdicts'],
           seal=digest(folder/'sealed.json'),protocol=digest(OUT/'protocol.json')))
    return accepted


def state(split,phase):
    publish(OUT/'state.json',dict(pid=os.getpid(),time=time.time(),split=split,phase=phase))


def main():
    files=[Path(k) for k in ('iter2_bank.py','iter2_index.py','iter2_library.py','iter2_wire.py','iter2_joint.py',
        'joint_c.py','center_probe.py','iter2_rank.py','size_slots.py')]
    assert digest(BASE/'C/sealed.json')==read(BASE/'metrics/C.json')['sealed_sha256']
    pin(OUT/'protocol.json',dict(inputs={p.name:digest(p) for p in files},base=digest(BASE/'C/sealed.json'),
        bank=digest(ix.ROOT/'index.json'),parent=digest(ix.PARENT),previous=digest(I/'transfer/report.json'),
        rule='incumbent C plus joint and first 3 checked distinct image neighbors; +.010 registered score, -.015 envelope',
        gate=GATE,controls='dev only: 1,3,without joint and unattainable oracle. validation only primary paired choice'))
    for split in ('dev','val'):
        state(split,'retrieve')
        folder=OUT/split
        if not (folder/'sealed.json').exists():prepare(split,folder)
        state(split,'score')
        if not assess(split,folder):
            state(split,'no_release');return
    state('val','passed_review_required')


if __name__=='__main__':
    os.umask(0o077)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main()
        except Exception as e:
            publish(OUT/'failure.json',dict(kind=type(e).__name__,at=time.time()))
            raise

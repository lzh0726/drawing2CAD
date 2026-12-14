"""Confirm the four proxy recoveries by rendering actual CAD. Dev60 only."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,time,base64,fcntl
import numpy as np
from bench_manifest import digest,read,publish,lines,MAN,RUN
import iter35_pose_screen as s
import iter33_measure as src
from iter2_bank import visual,cp
from iter2_joint import sha,pin,FIELDS,NORM,SCALE,RAW
from iter11_datum import frame,offset,rotation,transform
from iter11_occt import choose
from iter18_dev import OUT as PRIOR,summary

OUT=s.I/'pose_confirm'


def state(phase):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def prepare():
    r=read(s.OUT/'report.json')
    assert r['status']=='completed' and r['seal']==digest(s.OUT/'sealed.json')
    plans=read(s.OUT/'sealed.json')
    assert plans['protocol']==digest(s.OUT/'protocol.json')==r['protocol']
    cfg=read(s.OUT/'protocol.json')
    assert cfg['script']==digest(Path('iter35_pose_screen.py')) and cfg['pose']==digest(Path('iter11_pose.py'))
    assert cfg['source']==digest(src.OUT/'sealed.json') and cfg['images']==digest(MAN/'image_dev.jsonl')
    assert cfg['drop']==.015 and sum(len(v['rows']) for v in plans['groups'].values())==308
    pin(OUT/'protocol.json',dict(screen=digest(s.OUT/'report.json'),scripts={f:digest(Path(f)) for f in
        ['iter35_confirm.py','iter11_datum.py','iter11_occt.py','iter33_measure.py','iter2_bank.py']},
        rule='Original registered silhouette within .015 and visual improvement >.010, preserve old if fill difference >=.20. Use source datum.',
        controls='Same without material protection. Per-case retrospective upper over four rotated programs. No validation or test.',
        gate='Norm +.010 or better, lower95 positive, Raw Scale single unchanged or better, zero timeout.'))
    values=read(src.OUT/'sealed.json')['values']
    work,groups,photos,_,_=src.inputs()
    cp.OUT=OUT
    bridge=cp.sandbox()
    def pose(t):
        i,h,k=t
        code=work[h][1]
        dim,center,vol=frame(bridge,code)
        delta,_=offset(k,dim,center)
        new=transform(code,k)
        if np.linalg.norm(delta)>1.e-6*dim.max():
            new+='\nresult = result.translate('+repr(tuple(delta.tolist()))+')'
        d,c,v=frame(bridge,new)
        assert np.allclose(d,abs(rotation(k))@dim,rtol=1e-5,atol=1e-5)
        assert np.allclose(c,rotation(k)@center+delta,atol=1e-5*dim.max())
        assert np.isclose(vol,v,rtol=1e-6)
        info=visual(bridge,photos[i],new)
        assert info['ok'] and info['sha']==sha(new)
        return h,dict(**info,code=new,k=k)
    tasks=[]
    for i,g in plans['groups'].items():
        a=g['incumbent']
        assert a==groups[i]['keys'][groups[i]['winner']]
        old=g['rows'][a]
        for h,w in g['rows'].items():
            if w['reg']<old['reg']-.015 and w['identity']<old['identity']-.015 and w['best']>=old['identity']-.015:
                tasks.append((i,h,w['k']))
    assert len(tasks)==r['crossed']['programs']==4
    with ThreadPoolExecutor(4) as ex:proposals=dict(ex.map(pose,tasks))
    selected={}
    for i,g in plans['groups'].items():
        additions={h:proposals[h] for h in g['rows'] if h in proposals}
        if not additions:continue
        old=g['incumbent']
        original=visual(bridge,photos[i],work[old][1])
        assert original['ok'] and abs(original['reg']-values[old]['reg'])<.001
        safe={h:a for h,a in additions.items() if abs(values[old]['geo'][0]-values[h]['geo'][0])<.20}
        selected[i]=dict(original=original,candidates=additions,protected=choose(original,safe),visual=choose(original,additions))
    assert len(selected)==3
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),choices=selected))


def assess():
    from score_stage import p1
    records=read(OUT/'sealed.json')
    assert records['protocol']==digest(OUT/'protocol.json')
    assert all(digest(Path(f))==h for f,h in read(OUT/'protocol.json')['scripts'].items())
    fp=''.join(digest(p1.LEGACY/f) for f in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    prev=read(PRIOR/'report.json')
    assert prev['scoring']==fp and not prev['timeouts'] and prev['pairs']==digest(PRIOR/'paired.json')
    old={i:v['combined'] for i,v in read(PRIOR/'paired.json').items()}
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    assert refs.keys()==old.keys() and len(refs)==60
    choices=records['choices']
    tasks=[(i,h,v) for i,g in choices.items() for h,v in g['candidates'].items()]
    def score(t):
        i,h,v=t
        step=Path(refs[i]['step_path'])
        assert digest(step)==refs[i]['step_sha256'] and sha(v['code'])==v['sha']
        dest=OUT/'scores'/(sha(refs[i]['step_sha256']+fp+v['code'])+'.json')
        if not dest.exists():
            code=chr(96)*3+'python\n'+v['code']+'\n'+chr(96)*3
            r=p1.transport.metric(p1.runtime,p1.bridge,code,base64.b64encode(step.read_bytes()).decode())
            assert 0<=r[NORM]<=1.000001
            pin(dest,dict(**{key:r[key] for key in FIELDS},timeout=r.get('status')=='scoring_timeout'))
        return h,read(dest)
    with ThreadPoolExecutor(4) as ex:results=dict(ex.map(score,tasks))
    pin(OUT/'paired.json',results)
    def metrics(mode):
        pairs=[]
        for i,a in old.items():
            b=a
            if i in choices:
                row=choices[i]
                if mode=='upper':
                    b=max([a]+[results[k] for k in row['candidates']],key=lambda r:r[NORM])
                elif row[mode]!='prior':b=results[row[mode]]
            pairs.append((a,b))
        return {f:summary(*np.array([[a[f],b[f]] for a,b in pairs],float).T) for f in FIELDS}
    groups={mode:metrics(mode) for mode in ('protected','visual','upper')}
    got=groups['protected']
    timeouts=sum(v['timeout'] for v in results.values())
    accepted={k:sum(row[k]!='prior' for row in choices.values()) for k in ('protected','visual')}
    ok=got[NORM]['delta']>=.010 and got[NORM]['ci95'][0]>0 and all(got[t]['delta']>=0 for t in (RAW,SCALE,'valid_single'))
    pin(OUT/'report.json',dict(status='completed',n=60,confirmed=sum(
        c['reg']>=g['original']['reg']-.015 for g in choices.values() for c in g['candidates'].values()),
        executed=len(results),accepted=accepted,scoring=fp,groups=groups,passed=bool(ok and not timeouts),
        protocol=records['protocol'],seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json'),timeouts=timeouts))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('render')
                if not (OUT/'sealed.json').exists():prepare()
                state('score')
                assess()
                state('completed')
            except Exception:
                state('attention_required')
                raise

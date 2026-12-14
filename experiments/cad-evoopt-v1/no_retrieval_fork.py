"""Paired Dev60 pilot. No train bank, retrieval decisions or STEP read in this process."""
import base64
import fcntl
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

import center_probe as cp
from bench_manifest import RUN, MAN, digest, read, lines, publish
from iter2_joint import pin, sha, BASE
from iter2_rank import registered
from iter2_wire import wire_score
from iter27_planes import estimate
from iter28_section import extract
from iter28_gate import verify, accept
from iter30_circles import build

OUT = RUN/'no_retrieval/dev_fork_v1'
JOINT = RUN/'iteration2/joint_after_B/dev'
cv2.setNumThreads(1)


def choose(pool, keys, guard=False):
    old = pool['C']
    choices = []
    for k in keys:
        x = pool[k]
        if x['reg'] < old['reg']-.015 or x['score'] <= old['score']+.010:
            continue
        if guard and k.startswith('section') and abs(x['fill']-old['fill']) >= .20:
            continue
        choices.append(k)
    return max(choices, key=lambda k:pool[k]['score'], default='C')


def measure(bridge, row, program, render=True):
    try:
        obj = bridge.sandbox_run(dict(exec_render=True, code=program, render_views=render,
                                  audit_projection=True, cand_timeout=90), timeout=135)
    except bridge.OCCTCandidateError:
        return None
    if not obj.get('ok') or not obj['report']['valid_single']:
        return None
    m = obj['report']
    dim = np.asarray(m['dimensions'])
    result = dict(code=program, sha=sha(program), dimensions=dim.tolist(), center=m['center'],
                  span=float(np.max(np.array(m['boxes'])[:,2:])), fill=float(m['volume']/np.prod(dim)))
    if render:
        images = [base64.b64decode(v) for v in obj['pngs_b64']]
        reg = registered(row['images'], images, m['boxes'])['reg']
        wire = wire_score(row['images'], images, m['boxes'])
        result.update(reg=reg,wire=wire,score=.4*reg+.6*wire)
    return result


def section(bridge, row, gray, base, axis):
    r = extract(gray,estimate(gray,axis))
    if r is None or not accept(verify(gray,r)):
        return None
    mask,h = r['mask'],r['half_px']
    code = build(mask,axis,h,scale=.25)
    tmp = measure(bridge,row,code,False) if code else None
    if not tmp:
        return None
    ratio = base['span']/tmp['span']
    c,d = np.array(base['center']),np.array(base['dimensions'])
    anchor = np.rint(2*c/d)*.5
    fixed = (abs(anchor)<=.5)&(abs(c/d-anchor)<1e-5)
    desired = np.where(fixed,np.array(tmp['dimensions'])*ratio*anchor,c)
    origin = desired - ratio*np.array(tmp['center'])
    code = build(mask,axis,h,scale=float(.25*ratio),center=origin)
    candidate = measure(bridge,row,code) if code else None
    if candidate and np.allclose(candidate['center'],desired,rtol=1e-5,atol=1e-5*max(d)):
        return candidate


def inputs(row, seals, joint):
    i = row['id']
    assert set(row)=={'id','images'} and len(row['images'])==8
    assert all(Path(f).name==f'{i}_{k}.png' for k,f in enumerate(row['images']))
    cases = {s:seals[s][i]['code'] for s in 'ABC'}
    a = next(RUN/'diagnostics'/tag/'selected'/(i+'.json') for tag in
             ('joint_dimensions','joint_confirm') if (RUN/'diagnostics'/tag/'selected'/(i+'.json')).exists())
    ja = read(a)
    assert any(digest(f)==ja['before_hash'] and read(f)['code']==cases['A']
               for f in (BASE/'A'/i).glob('a?.json'))
    b = JOINT/'blind'/(i+'.json')
    assert digest(b)==joint[i] and read(b)['origin']==sha(cases['B'])
    cases.update(joint_A=ja['code'],joint_B=read(b)['code'])
    return cases


def main():
    audit = read(RUN/'manifest_audit.json')
    assert digest(MAN/'bench.jsonl')==audit['blind_manifest']
    rows = lines(MAN/'image_dev.jsonl')
    assert len(rows)==len({r['id'] for r in rows})==60 and rows==lines(MAN/'bench.jsonl')[:60]
    seals = {}
    for s in 'ABC':
        obj = read(BASE/s/'sealed.json')
        assert obj['stage']==s and obj['model']=='qwen4-35b'
        seals[s] = {r['id']:r for r in obj['rows']}
    joint = {r['id']:r['sha'] for r in read(JOINT/'sealed.json')}
    initial = {r['id']:inputs(r,seals,joint) for r in rows}
    cp.OUT=OUT
    bridge=cp.sandbox()
    evidence={r['id']:dict(pixels=[digest(Path(f)) for f in r['images']],
                   candidates={k:sha(c) for k,c in initial[r['id']].items()}) for r in rows}
    pin(OUT/'protocol.json',dict(dataset='Dev-Evolve 60',retrieval=False,weights='frozen base',
        inputs=evidence,primary='guarded vs C',script=digest(Path(__file__)),
        terms='Use only same-image generated A/B/C and joint candidates and analytic sections from the 8 images.',
        runner={str(p):digest(p) for p in map(Path,['iter2_rank.py','iter2_wire.py','iter27_planes.py',
              'iter28_section.py','iter28_gate.py','iter30_circles.py','center_probe.py'])},
        gate='Development hypothesis only. Norm gain >=.01, no Raw or validity loss, no score timeouts.'))
    protocol=digest(OUT/'protocol.json')
    def run(row):
        i=row['id']
        f=OUT/'blind'/(i+'.json')
        if not f.exists():
            pool, seen = {}, {}
            for key,code in initial[i].items():
                if code not in seen:
                    seen[code]=measure(bridge,row,code)
                if seen[code]:pool[key]=seen[code]
            assert 'C' in pool and 'joint_B' in pool
            joint_keys=[k for k in ['joint_B','joint_A','A','B'] if k in pool]
            gray=np.stack([cv2.imread(p,cv2.IMREAD_GRAYSCALE) for p in row['images']])
            analytic=[]
            for a in range(3):
                new=section(bridge,row,gray,pool['C'],a)
                if new:
                    k='section_'+str(a)
                    pool[k]=new
                    analytic.append(k)
            arms=dict(C='C', joint_B=choose(pool,['joint_B']), fork=choose(pool,joint_keys),
                      section_only=choose(pool,analytic), combined=choose(pool,joint_keys+analytic),
                      guarded=choose(pool,joint_keys+analytic,True))
            pin(f,dict(id=i,protocol=protocol,pool=pool,arms=arms))
        q=read(f)
        assert q['id']==i and q['protocol']==protocol
        return i,digest(f)
    marker={}
    with ThreadPoolExecutor(16) as ex:
        for i,h in ex.map(run,rows):
            marker[i]=h
            publish(OUT/'progress.json',dict(phase='predict',n=len(marker),pid=os.getpid()))
    pin(OUT/'sealed.json',dict(protocol=protocol,rows=marker))
    publish(OUT/'progress.json',dict(phase='sealed',n=60))


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'predict.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()

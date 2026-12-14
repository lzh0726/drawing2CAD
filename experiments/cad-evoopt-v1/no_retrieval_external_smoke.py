"""Input-only smoke test using newly constructed, paired out-of-catalog mechanical parts."""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from io import BytesIO
from bench_manifest import RUN,digest,write,read
from iter2_joint import pin,sha,FIELDS,NORM,BASE
from evo_search import bridge

NAME='new_parts_v1'
ROOT=RUN/'no_retrieval'
REF=ROOT/'smoke_evaluation'/NAME
INBOX=ROOT/'inbox'/NAME
OUT=ROOT/'inference'/NAME


def build():
    # Each matched pair shares the main envelope. Change one geometric feature per pair.
    for sign in (-1,1):
        x=sign*13
        yield 'slot_offset',sign,(
            'a=cq.Workplane("XY").box(87,53,11)\n'
            f't=cq.Workplane("XY").center({x},4).slot2D(32,11,angle=25).extrude(16,both=True)\n'
            'result=a.cut(t).faces(">Z").workplane().pushPoints([(-35,-18),(35,-18)]).hole(6)')
        yield 'flange_bore',sign,(
            'a=cq.Workplane("XY").circle(38).extrude(8)\n'
            'b=cq.Workplane("XY").circle(19).extrude(27)\n'
            f'c=cq.Workplane("XY").circle({12+sign*3}).extrude(30)\n'
            't=cq.Workplane("XY").pushPoints([(-28,0),(28,0),(0,28),(0,-28)]).circle(3.5).extrude(11)\n'
            'result=a.union(b).cut(c).cut(t)')
        yield 'upright_side',sign,(
            'a=cq.Workplane("XY").box(79,41,8)\n'
            f'b=cq.Workplane("XY").box(10,41,39).translate(({sign*29},0,22))\n'
            't=cq.Workplane("YZ").center(0,28).circle(8).extrude(50,both=True)\n'
            'result=a.union(b).cut(t)')
        yield 'pocket_depth',sign,(
            'a=cq.Workplane("XY").box(75,51,30)\n'
            f't=cq.Workplane("XY").box(43,29,{15+sign*7}).translate((6,0,{16-(15+sign*7)/2}))\n'
            'result=a.cut(t)')


def prepare():
    def one(job):
        label,sign,body=job
        code='import cadquery as cq\n'+body+'\n'
        w=bridge()
        r=w.sandbox_run(dict(exec_render=True,code=code,render_views=True,cand_timeout=95),timeout=145)
        assert r.get('ok') and r['report']['valid_single'] and len(r['pngs_b64'])==8,label
        blobs=[base64.b64decode(x) for x in r['pngs_b64']]
        planes=[]
        for b in blobs:
            im=Image.open(BytesIO(b)).convert('RGBA')
            assert im.size==(256,256)
            img=Image.new('RGB',im.size,'white')
            img.paste(im,mask=im.getchannel('A'))
            planes.append(img.tobytes())
        i=hashlib.sha256(b''.join(planes)).hexdigest()[:24]
        step,rep=w.sandbox_run(dict(code=code),timeout=145)
        assert rep['valid_single']
        f=REF/'private'/(i+'.step')
        if not f.exists():write(f,step,immutable=True)
        for j,b in enumerate(blobs):
            write(INBOX/sha('job-'+i)[:16]/(str(j)+'.png'),b,immutable=True)
        return dict(id=i,group=label,side=sign,step=digest(f),design=sha(code))
    with ThreadPoolExecutor(4) as pool:rows=list(pool.map(one,build()))
    assert len({r['id'] for r in rows})==len(rows)==8
    pin(REF/'protocol.json',dict(synthetic=True,script=digest(Path(__file__)),cases=rows,
        cohort='Four paired interventions; new procedural shapes under the same camera assumptions. Not a primary test.',
        main='All 8 original C vs frozen union; failure=0; re-import STEP and check validity. No choice by true score.'))
    print('Prepared',len(rows),'independent input directories')


def score():
    report=read(OUT/'report.json')
    lock=read(REF/'protocol.json')
    assert lock['script']==digest(Path(__file__)) and report['policy']==digest(OUT/'policy.json')
    assert not report['retrieval'] and report['n']==8
    assert set(report['choices'])=={r['id'] for r in lock['cases']}
    assert report['seals']['C']==digest(OUT/'C/sealed.json')
    c={x['id']:x for x in read(OUT/'C/sealed.json')['rows']}
    from score_stage import p1
    fp=''.join(digest(p1.LEGACY/k) for k in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==read(BASE/'metrics/C.json')['scoring_implementation']
    def one(case):
        i=case['id']
        f=REF/'private'/(i+'.step')
        d=OUT/'outputs'/i
        assert digest(f)==case['step'] and digest(d/'result.json')==report['choices'][i]
        rec=read(d/'result.json')
        assert rec['original']==sha(c[i]['code'] or '') and rec['policy']==report['policy']
        def metric(code):
            if not code:return {k:0 for k in [*FIELDS,'timeout']}
            a=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',base64.b64encode(f.read_bytes()).decode())
            return dict(**{k:a[k] for k in FIELDS},timeout=bool(a.get('scoring_timeout') or a.get('status')=='scoring_timeout'))
        base=metric(c[i]['code'])
        if rec['valid_single']:
            assert digest(d/'result.step')==rec['step'] and digest(d/'result.py')==rec['code']
            prediction=base if rec['original']==rec['code'] else metric((d/'result.py').read_text())
        else:prediction=metric('')
        return dict(group=case['group'],side=case['side'],choice=rec['selection'],C=base,union=prediction)
    with ThreadPoolExecutor(4) as pool:rows=list(pool.map(one,lock['cases']))
    table={k:{a:float(np.mean([r[k][a] for r in rows])) for a in [*FIELDS,'timeout']} for k in ('C','union')}
    pin(REF/'summary.json',dict(synthetic=True,n=8,report=digest(OUT/'report.json'),protocol=digest(REF/'protocol.json'),
        scoring=fp,valid_reimport=report['valid_single'],arms=table,cases=rows))
    print('Completed',report['valid_single'],table['union'][NORM])


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    if sys.argv[1:]==['prepare']:prepare()
    elif sys.argv[1:]==['score']:score()
    else:raise SystemExit('Expected prepare or score')

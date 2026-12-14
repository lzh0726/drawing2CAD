"""Dev-Mine: screen reoriented candidates first, then require agreement on geometry overrides."""
import base64,fcntl,os,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from bench_manifest import RUN,SIM,read,digest,lines,publish
from iter2_joint import pin,sha,NORM,BASE,FIELDS
from iter4_spatial_mine import OUT as ORIG
from iter9_selective import OUT as MASK,summary
from iter9_neighbors import MINE as GEO
from iter16_transfer import OUT as EST
from iter11_datum import check
import iter13_val as pose

OUT=RUN/'iteration2/pose_agreement_mine'


def state(phase,**more):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**more))


def inputs():
    info=read(SIM/'split_audit.json')
    src=SIM/'phase1_cases.jsonl'
    assert info['status']=='passed' and not any(info['intersections'].values())
    assert digest(src)==info['phase1_cases_sha256'] and digest(pose.ix.PARENT)==info['pool_candidates_sha256']
    images=[dict(id=r['id'],images=r['images']) for r in lines(src) if r['split']=='dev_mine']
    ids={r['id'] for r in images}
    assert len(images)==len(ids)==200 and ids.isdisjoint(r['id'] for r in lines(pose.ix.PARENT))
    scripts=['iter18_mine','iter11_pose','iter11_occt','iter11_datum','iter13_val','iter2_library','iter2_bank','iter2_index','iter9_selective']
    assert read(MASK/'mine_selected.json')['gate']==digest(MASK/'mine_gate.json')
    assert read(MASK/'protocol.json')['threshold']==.20
    for p in (ORIG,GEO,EST/'mine'):
        assert read(p/'report.json')['seal']==digest(p/'sealed.json')
    pin(OUT/'protocol.json',dict(scripts={s:digest(Path(s+'.py')) for s in scripts},
        sources=[digest(d/'sealed.json') for d in (ORIG,GEO,EST/'mine')],mask=digest(MASK/'mine_gate.json'),
        queries=digest(src),gallery=digest(pose.ix.ROOT/'index.json'),split=digest(SIM/'split_audit.json'),
        population='200 dev_mine, retrieval only. No generated arms, test or validation.',
        rule='P first: 24 proper rotations and preserve box datum, delta>.010 and silhouette loss<=.015. Otherwise G: spread>=.20 AND matched==kernel.',
        primary='P then G versus original. Report P, unprotected geometry, G, and base separately.',
        gate='mean gain>=.01, paired lower95>0, exceeds both P and G, no decline valid_single, Scale, Raw, no timeout.',
        seed=42,resamples=10000))
    return images


def select(images):
    check()
    pose.state=state
    if not (OUT/'shortlist.json').exists():
        state('retrieve',n=0)
        table,count=pose.retrieve(images,'retrieve')
        pin(OUT/'exclusions.json',dict(excluded_union=count))
        pin(OUT/'shortlist.json',table)
    state('admit')
    if not (OUT/'admitted.json').exists():pose.admit(images,OUT)
    near=read(OUT/'admitted.json')['neighbors']
    original=read(ORIG/'admitted.json')['neighbors']
    high=read(MASK/'mine_gate.json')
    geo=read(GEO/'sealed.json')
    est=read(EST/'mine/sealed.json')
    valid={r['id']:r['sha'] for r in read(ORIG/'sealed.json')}
    assert len(valid)==200 and near.keys()==original.keys()==geo.keys()==est.keys()==valid.keys()==high.keys()
    assert all(len(v)<=3 for v in near.values())
    bridge=pose.cp.sandbox()
    admission=digest(OUT/'admitted.json')
    protocol=digest(OUT/'protocol.json')
    def one(img):
        i=img['id']
        f=ORIG/'blind'/(i+'.json')
        assert digest(f)==valid[i]
        b=read(f)
        base=b['arms']['value']
        assert base is not None and base==geo[i]['original']==est[i]['initial']
        m=geo[i]['matched']
        assert est[i]['before']==m
        g=m if high[i] and m==est[i]['after'] else base
        for j,p in enumerate(original[i]):
            assert sha(pose.training_code(p))==b['candidates'][j]['sha']
        assert all(b['candidates'][j]['ok'] for j in (base,m,g))
        # Same visual records as Dev60, adapted to the existing trial function. No scores in these records.
        legacy=OUT/'prior/blind'/(i+'.json')
        pin(legacy,dict(three=str(base),visual={str(j):v for j,v in enumerate(b['candidates'])}))
        dest=OUT/'blind'/(i+'.json')
        if not dest.exists():
            answer=pose.trial(bridge,img,OUT/'prior',{i:digest(legacy)},near[i])
            p='rotated' if answer['choice']!='prior' else base
            plans=dict(base=base,geometry=m,guarded=g,pose=p,combined=p if p!=base else g)
            pin(dest,dict(answer=answer,plans=plans,protocol=protocol,admission=admission))
        row=read(dest)
        assert row['protocol']==protocol and row['admission']==admission and row['answer']['id']==i
        return dict(id=i,sha=digest(dest))
    state('render',n=0)
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows=[]
        for r in pool.map(one,images):
            rows.append(r)
            if len(rows)%10==0:state('render',n=len(rows))
    plans=[read(OUT/'blind'/(r['id']+'.json'))['plans'] for r in rows]
    changes={k:sum(d[k]!=d['base'] for d in plans) for k in ('geometry','guarded','pose','combined')}
    changes['guarded_added']=sum(d['combined']!=d['pose'] for d in plans)
    changes['both']=sum(d['pose']!=d['base'] and d['guarded']!=d['base'] for d in plans)
    assert changes['combined']==changes['pose']+changes['guarded']-changes['both']
    pin(OUT/'sealed.json',dict(rows=rows,protocol=protocol,admission=admission,changes=changes,
        rotated_search_excluded=read(OUT/'exclusions.json')['excluded_union']))

def assess():
    from score_stage import p1
    state('occt')
    seal=read(OUT/'sealed.json')
    cfg=read(OUT/'protocol.json')
    assert seal['admission']==digest(OUT/'admitted.json') and seal['protocol']==digest(OUT/'protocol.json')
    assert all(digest(Path(k+'.py'))==v for k,v in cfg['scripts'].items())
    fp=''.join(digest(p1.LEGACY/k) for k in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==read(ORIG/'report.json')['scoring']==read(BASE/'metrics/C.json')['scoring_implementation']
    src=SIM/'phase1_cases.jsonl'
    assert cfg['queries']==digest(src)
    refs={q['id']:q for q in lines(src) if q['split']=='dev_mine'}
    assert {r['id'] for r in seal['rows']}==refs.keys() and len(seal['rows'])==200
    old=read(ORIG/'admitted.json')['neighbors']
    def score(t):
        i=t['id']
        f=OUT/'blind'/(i+'.json')
        assert digest(f)==t['sha']
        row=read(f)
        ref=refs[i]
        def lookup(j):
            rotated=j=='rotated'
            code=row['answer']['code'] if rotated else pose.training_code(old[i][j])
            if rotated:assert sha(code)==row['answer']['sha']
            dest=(OUT if rotated else ORIG)/'scores'/(sha(ref['step_sha256']+fp+code)+'.json')
            if not dest.exists():
                assert rotated
                step=Path(ref['step_path'])
                assert digest(step)==ref['step_sha256']
                r=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',base64.b64encode(step.read_bytes()).decode())
                pin(dest,dict(**{k:r[k] for k in FIELDS},timeout=r.get('status')=='scoring_timeout'))
            m=read(dest)
            assert 0<=m[NORM]<=1.000001
            return m
        scores={j:lookup(j) for j in set(row['plans'].values())}
        return i,{k:scores[j] for k,j in row['plans'].items()}
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows=dict(pool.map(score,seal['rows']))
    pin(OUT/'paired.json',rows)
    def values(k,f=NORM):return np.array([rows[i][k][f] for i in sorted(rows)],float)
    assert abs(values('base').mean()-read(ORIG/'report.json')['methods']['value']['mean'][NORM])<1.e-9
    assert abs(values('geometry').mean()-read(GEO/'report.json')['methods']['matched']['mean'][NORM])<1.e-9
    methods={k:{f:summary(values('base',f),values(k,f)) for f in FIELDS} for k in ('geometry','guarded','pose','combined')}
    vs={k:summary(values(k),values('combined')) for k in ('pose','guarded','geometry')}
    timeouts=sum(any(d['timeout'] for d in r.values()) for r in rows.values())
    m=methods['combined']
    passed=bool(m[NORM]['delta']>=.01 and m[NORM]['ci95'][0]>0 and not timeouts and
        all(vs[k]['delta']>0 for k in ('pose','guarded')) and all(m[f]['delta']>=0 for f in ('iou_raw','valid_single','iou_scale_aligned')))
    pin(OUT/'report.json',dict(n=200,passed=passed,methods=methods,combined_vs=vs,scoring=fp,timeouts=timeouts,
        changes=seal['changes'],rotated_search_excluded=seal['rotated_search_excluded'],
        protocol=seal['protocol'],seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json')))


if __name__=='__main__':
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('check')
                images=inputs()
                if not (OUT/'sealed.json').exists():select(images)
                assess()
                state('completed')
            except Exception:
                state('attention_required')
                raise

"""Dev-Mine frame transfer. All 162 archived C winners and all 200 gen_014 answers, without labels for selection."""
import base64,fcntl,os,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from bench_manifest import read,lines,digest,RUN,SIM,publish
from iter2_joint import sha,pin,FIELDS,NORM,RAW,SCALE
from iter2_bank import visual,select,cp,ix
from iter9_selective import summary
from iter57_frame import reframe,execute
from score_stage import p1

I=RUN/'iteration2'
OUT=I/'frame_mine'
BANK=I/'spatial_mine200'
OLD=I/'pose_pool_mine'
HIST=SIM/'diagnostics_1212/ceiling'
MAN=SIM/'phase1_cases.jsonl'


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,at=time.time(),pid=os.getpid(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def sources():
    assert digest(MAN)=='2b45c482867cef52e1a19d799a1295db1db9a44ac8f3dbb0e4615f7996bbd84c'
    audit=read(SIM/'split_audit.json')
    assert audit['status']=='passed' and not any(audit['intersections'].values())
    assert digest(ix.PARENT)==audit['pool_candidates_sha256'] and digest(MAN)==audit['phase1_cases_sha256']
    images={r['id']:r['images'] for r in lines(MAN) if r['split']=='dev_mine'}
    pool={x['id'] for x in lines(ix.PARENT)}
    assert len(images)==200 and pool.isdisjoint(images)
    assert digest(BANK/'sealed.json')=='c2305fe183226901c7515799062cb1268aacc776918f06d18c3cf1a7a100eb5f'
    assert digest(OLD/'sealed.json')=='dba2ba31551ed6b5dffbfc6f70c3283eac8f6006f179d0795ed0f4b002797b4f'
    bank={h['id']:h['sha'] for h in read(BANK/'sealed.json')}
    old=read(OLD/'sealed.json')['rows']
    assert bank.keys()==old.keys()==images.keys()
    assert digest(HIST/'summary.json')=='e76dc740e0ba2e8ebea4a4f7a4c5d2a0c5db71ac1d2fc4bad0528be8d3f86a82'
    for name in ('candidate_meta.jsonl','blind_candidates.jsonl','blind_scores.jsonl'):
        assert digest(HIST/name)==read(HIST/'summary.json')['sha256'][name]
    finals={r['id']:r['stages']['final'] for r in lines(HIST/'candidate_meta.jsonl') if r['split']=='dev_mine'}
    assert finals.keys()==images.keys()
    valid={r['id']:r['valid_single'] for r in lines(HIST/'blind_scores.jsonl') if finals.get(r['id'])==r['key']}
    codes={}
    for r in lines(HIST/'blind_candidates.jsonl'):
        i=r['id']
        if finals.get(i)!=r['key']:continue
        assert r['images']==images[i] and (not valid[i] or sha(r['code'].strip())==finals[i])
        codes[i]={'gen014':r['code'].strip() if valid[i] else ''}
    assert len(codes)==200 and sum(map(bool,valid.values()))==199
    batches={}
    for k in range(0,720,48):
        d=RUN/'native_labels'/f'batch-{k:03d}'
        z=read(d/'C/sealed.json')
        assert z['stage']=='C' and z['model']=='qwen4-35b' and len(z['rows'])==48
        original={r['id']:r['images'] for r in lines(d/'inputs.jsonl')}
        batches[d.name]=[digest(d/'inputs.jsonl'),digest(d/'C/sealed.json')]
        for r in z['rows']:
            i=r['id']
            if i not in codes:continue
            assert original[i]==images[i] and 'abc' not in codes[i]
            assert r['valid_single'] and not r['truncated'] and r['code']==read(d/'C'/i/'winning.json')['winner']['code']
            codes[i]['abc']=r['code']
    assert sum('abc' in val for val in codes.values())==162
    jobs={}
    for i,photos in images.items():
        assert len(photos)==8 and all(Path(v).resolve().is_relative_to(Path('/data/lzh/datasets/zero_to_cad/assets/train')) for v in photos)
        p=OLD/'blind'/(i+'.json')
        b=BANK/'blind'/(i+'.json')
        assert digest(p)==old[i]['file'] and digest(b)==bank[i]
        vals=read(b)['candidates']
        valid={str(k):q for k,q in enumerate(vals) if q['ok']}
        assert len(vals)==3 and valid
        donor=max(valid,key=lambda k:valid[k]['reg'])
        rec=read(p)['candidates']['f'+donor]
        assert rec['source'] in pool and sha(rec['code'])==valid[donor]['sha']==rec['sha']
        jobs[i]=(dict(id=i,images=photos),valid,rec['code'],codes[i])
    return jobs,batches


def transfer(api,code,geometry):
    if not code:return dict(status='invalid_source',same='',both='')
    src=execute(api,code)
    if not geometry or not src:return dict(status='measurement',same=code,both=code)
    c,d=[np.array(src[k]) for k in ('center','dimensions')]
    u,g=[np.array(geometry[k]) for k in ('center','dimensions')]
    scale=float(g.max()/d.max())
    shift=float(np.max(abs(c-u))/d.max())
    assert scale>0 and np.isfinite(scale) and src['volume']>0
    ratio=scale if abs(scale-1)>1.e-5 else 1.
    pos=u if shift>1.e-5 else c
    new=reframe(code,c,pos,ratio)
    status='same'
    if new!=code:
        report=execute(api,new)
        if not report:status='invalid'
        elif (np.max(abs(report['center']-pos))>.002*d.max()*ratio or
              np.max(abs(report['dimensions']-d*ratio))>.002*d.max()*ratio or
              abs(report['volume']/src['volume']/ratio**3-1)>.002):status='geometry'
        else:status='validated'
    return dict(status=status,same=code,both=new if status=='validated' else code,scale=scale,shift=shift)


def make(task,api):
    img,bank,donor,codes=task
    geo=execute(api,donor)
    res={arm:transfer(api,code,geo) for arm,code in codes.items()}
    if 'abc' in res:
        base=visual(api,img,codes['abc'])
        assert base['ok'] and base['sha']==sha(codes['abc'])
        choice=select(dict(base=base,**bank),list(bank))
        res['abc']['bank_choice']=None if choice=='base' else bank[choice]['sha']
    return dict(id=img['id'],donor=sha(donor),answers=res)



def seal(jobs,api):
    lock=digest(OUT/'protocol.json')
    def one(i):
        f=OUT/'blind'/(i+'.json')
        if not f.exists():pin(f,dict(protocol=lock,**make(jobs[i],api)))
        v=read(f)
        assert v['id']==i and v['protocol']==lock and v['donor']==sha(jobs[i][2])
        assert {k:t['same'] for k,t in v['answers'].items()}==jobs[i][3]
        return i,digest(f)
    hashes={}
    with ThreadPoolExecutor(6) as pool:
        for i,h in pool.map(one,sorted(jobs)):
            hashes[i]=h
            state('blind',len(hashes))
    pin(OUT/'sealed.json',dict(protocol=lock,files=hashes))


def score(jobs,fp):
    lock=read(OUT/'sealed.json')
    assert digest(OUT/'protocol.json')==lock['protocol'] and jobs.keys()==lock['files'].keys()
    refs={r['id']:r for r in lines(MAN) if r['split']=='dev_mine'}
    assert jobs.keys()==refs.keys() and digest(MAN)==read(OUT/'protocol.json')['cases']
    assert digest(OLD/'report.json')=='80895835b1294d800b9acb53713ae8ed5ee4bb93fdab7c32966266fe69959d32'
    info=read(OLD/'report.json')
    assert fp==info['scoring'] and digest(OLD/'paired.json')==info['pairs'] and not info['timeouts']
    past=read(OLD/'paired.json')
    def one(i):
        f=OUT/'blind'/(i+'.json')
        assert digest(f)==lock['files'][i]
        row=read(f)
        ref=refs[i]
        step=Path(ref['step_path']).resolve()
        assert step.is_relative_to(Path('/data/lzh/datasets/zero_to_cad/assets/train')) and digest(step)==ref['step_sha256']
        payload=base64.b64encode(step.read_bytes()).decode()
        def measure(code):
            if not code:return dict(dict.fromkeys(FIELDS,0),timeout=False)
            dst=OUT/'scores'/(sha(ref['step_sha256']+fp+code)+'.json')
            if not dst.exists():
                q=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',payload)
                timeout=q.get('status')=='scoring_timeout'
                pin(dst,dict({k:0 if timeout else q[k] for k in FIELDS},timeout=timeout))
            ans=read(dst)
            assert all(0<=ans[k]<=1.000001 for k in FIELDS)
            return ans
        results={}
        for arm,x in row['answers'].items():
            result=dict(status=x['status'],same=measure(x['same']),both=measure(x['both']))
            results[arm]=result
            if arm=='abc':
                results['bank']=result
                if x['bank_choice'] is not None:
                    key=next(k for k,v in jobs[i][1].items() if v['sha']==x['bank_choice'])
                    m=past[i]['scores']['f'+key]
                    assert m==read(BANK/'scores'/(sha(ref['step_sha256']+fp+read(OLD/'blind'/(i+'.json'))['candidates']['f'+key]['code'])+'.json'))
                    results['bank']=dict(status='retrieval',same=m,both=m)
        return i,results
    results={}
    with ThreadPoolExecutor(4) as pool:
        for i,v in pool.map(one,sorted(jobs)):
            results[i]=v
            state('occt',len(results))
    pin(OUT/'paired.json',results)
    data={}
    for arm in ['abc','gen014','bank','selected_generation']:
        group='bank' if arm=='selected_generation' else arm
        rows=[x[group] for x in results.values() if group in x and (arm!='selected_generation' or x[group]['status']!='retrieval')]
        if not rows:continue
        def values(a,k):return np.array([v[a][k] for v in rows],float)
        metrics={k:summary(values('same',k),values('both',k)) for k in FIELDS}
        data[arm]=dict(n=len(rows),metrics=metrics,status=dict(Counter(r['status'] for r in rows)),
           timeouts=sum(v['same']['timeout'] or v['both']['timeout'] for v in rows),
           scale_changes=int((abs(values('both',SCALE)-values('same',SCALE))>.001).sum()))
    assert data['abc']['n']==data['bank']['n']==162 and data['gen014']['n']==200
    m=data['bank']['metrics']
    passed=m[NORM]['delta']>=.010 and m[NORM]['ci95'][0]>0 and all(m[k]['delta']>=-1e-9 for k in [RAW,SCALE,'valid_single']) and not any(v['timeouts'] for v in data.values())
    pin(OUT/'report.json',dict(status='completed',n=200,protocol=lock['protocol'],scoring=fp,
        seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json'),groups=data,passed=bool(passed)))


def run():
    state('verify')
    jobs,batches=sources()
    cp.OUT=OUT
    api=cp.sandbox()
    fp=''.join(digest(p1.LEGACY/k) for k in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    pin(OUT/'protocol.json',dict(batches=batches,cases=digest(MAN),scoring=fp,
        scripts={k:digest(Path(k+'.py')) for k in ('iter102_mine','iter2_bank','iter57_frame','iter55_cut','center_probe')},
        old=digest(OLD/'sealed.json'),bank=digest(BANK/'sealed.json'),archive=digest(HIST/'summary.json'),
        scope='Dev-Mine 200: gen014 all incl 1 invalid. ABC and ABC plus three original training neighbors use all 162 available C outputs. Overlap, not independent. No joint tuning or additional rotations.',
        rule='Only if generated: use the highest reg training neighbor for center and longest extent as in iter101. No change on failed validation. Candidate selection is frozen before transformation.',
        gate='ABC plus three neighbors on 162: paired Norm >= +.010, lower95 positive, Raw/Scale/single nondecreasing within 1e-9, zero timeouts. No automatic release.'))
    if not (OUT/'sealed.json').exists():seal(jobs,api)
    state('occt')
    score(jobs,fp)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.nice(14)
    os.umask(0o077)
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').is_file():
            try:
                run()
                state('completed',200)
            except Exception:
                state('attention_required')
                raise

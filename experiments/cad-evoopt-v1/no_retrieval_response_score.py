"""Score the frozen selected programs from all Dev60 arms against the official geometry."""
import base64,os
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from bench_manifest import RUN,MAN,read,digest,lines,publish
from iter2_joint import pin,sha,FIELDS,NORM,RAW,SCALE,BASE
from no_retrieval_response import OUT,MODES,REMAKE,SOURCE,SOURCES,policy,choose,rows_and_records


def picks():
    sign=read(OUT/'sealed.json')
    plan=read(OUT/'predict_policy.json')
    assert sign['protocol']==digest(OUT/'predict_policy.json') and sign['fixed']==digest(OUT/'fixed.json')
    assert plan['scorer']==digest(Path(__file__)) and plan['script']==digest(Path('no_retrieval_response_cad.py'))
    assert plan['source']==digest(OUT/'protocol.json') and read(OUT/'protocol.json')==policy()
    assert plan['fields']==digest(OUT/'fields.json') and plan['geometry']==digest(OUT/'geometry.json')
    rows,old=rows_and_records()
    ids=set(old)
    fixed=read(OUT/'fixed.json')
    assert fixed['protocol']==sign['protocol'] and set(fixed['decisions'])==ids
    assert set(sign['rows'])==set(REMAKE) and all(set(a)==ids for a in sign['rows'].values())
    programs={}
    selection={}
    def put(name,tag,key,r):
        s=r['sha']
        assert s==sha(r['code'])
        programs[(i,s)]=r['code']
        selection[i][name]=dict(sha=s,source=tag+'_'+key)
    for i in sorted(old):
        selection[i]={}
        fixed_row=fixed['decisions'][i]
        assert set(fixed_row)=={'original','median',*MODES}
        assert choose(old[i])['union']==fixed_row['original']
        for mode,(tag,key) in fixed_row.items():
            put('original' if mode=='original' else 'fixed_'+mode,tag,key,old[i][tag]['pool'][key])
        for mode in REMAKE:
            f=OUT/'blind'/mode/(i+'.json')
            assert digest(f)==sign['rows'][mode][i]
            r=read(f)
            assert r['id']==i and r['policy']==sign['protocol'] and r['mode']==mode
            obj=dict(p32=old[i]['p32'],p64=r['p64'],extra=r['extra'])
            tag,key=r['choice']
            assert choose(obj)['union']==r['choice']
            assert obj[tag]['pool'][key]['sha']==r['sha']
            put(mode,tag,key,obj[tag]['pool'][key])
    return old,programs,selection


def score():
    old,jobs,sel=picks()
    from score_stage import p1
    fp=''.join(digest(p1.LEGACY/k) for k in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==read(BASE/'metrics/C.json')['scoring_implementation']
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    assert set(refs)==set(sel) and len(refs)==60
    meta=read(SOURCE/'summary.json')
    assert meta['seal']==digest(SOURCE/'sealed.json')
    known={}
    for tag,d in SOURCES.items():
        assert meta['scores'][tag]==digest(d/'paired.json')
        assert read(d/'summary.json')['scoring']==fp
        raw=read(d/'paired.json')
        for i,item in old.items():
            for k,m in item[tag]['pool'].items():known[i,m['sha']]=raw[i][k]
    def evaluate(pair):
        if pair in known:return pair,known[pair]
        i,s=pair
        ref=refs[i]
        f=Path(ref['step_path'])
        assert f.resolve()==Path('/data/lzh/rsi/readonly_eval/splits/dev_steps')/(i+'.step') and digest(f)==ref['step_sha256']
        path=OUT/'scores'/(sha(ref['step_sha256']+fp+jobs[pair])+'.json')
        if not path.exists():
            m=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+jobs[pair]+'\n```',base64.b64encode(f.read_bytes()).decode())
            pin(path,dict(**{k:m[k] for k in FIELDS},timeout=bool(m.get('scoring_timeout') or m.get('status')=='scoring_timeout')))
        return pair,read(path)
    results={}
    with ThreadPoolExecutor(10) as pool:
        for future in as_completed([pool.submit(evaluate,t) for t in jobs]):
            pair,m=future.result()
            assert all(0<=float(m[k])<=1.000001 for k in FIELDS)
            results[pair]=m
            publish(OUT/'score_state.json',dict(phase='score',n=len(results),total=len(jobs),pid=os.getpid()))
    exact={i:{a:{**k,**results[i,k['sha']]} for a,k in row.items()} for i,row in sel.items()}
    pin(OUT/'paired.json',exact)
    ids=sorted(exact)
    names=list(exact[ids[0]])
    rng=np.random.default_rng(42).integers(60,size=(10000,60))
    def values(mode,f=NORM):return np.array([exact[i][mode][f] for i in ids],float)
    def compare(a,b):
        u=values(b)
        d=values(a)-u
        return dict(delta=float(d.mean()),ci=np.quantile(d[rng].mean(1),[.025,.975]).tolist(),
            wins=int((d>1e-6).sum()),losses=int((d< -1e-6).sum()),high_hurt=int(((u>=.78)&(d<-.08)).sum()),
            changed=sum(exact[i][a]['sha']!=exact[i][b]['sha'] for i in ids))
    tab={a:dict(**{f:float(values(a,f).mean()) for f in FIELDS},timeouts=int(values(a,'timeout').sum()),
               vs_old=compare(a,'original'),worst6=float(np.sort(values(a))[:6].mean())) for a in names}
    for name in REMAKE:tab[name]['vs_fixed']=compare(name,'fixed_'+name)
    assert all(abs(tab['original'][f]-meta['arms']['union'][f])<1.e-8 for f in FIELDS)
    a,b=tab['median'],tab['original']
    passed=a['vs_old']['delta']>=.005 and all(a[k]>=b[k] for k in (SCALE,RAW,'valid_single')) and not a['timeouts'] and not a['vs_old']['high_hurt']
    pin(OUT/'cases.json',[dict(id=i[:8],norm={a:exact[i][a][NORM] for a in names},
        picks={a:exact[i][a]['source'] for a in names}) for i in ids])
    pin(OUT/'summary.json',dict(n=60,arms=tab,primary_pass=passed,depth=compare('visibility','context'),
        volume=compare('adaptive','continued'),units=len(jobs),reused=len(set(jobs)&set(known)),scoring=fp,
        cases=digest(OUT/'cases.json'),scores=digest(OUT/'paired.json'),seal=digest(OUT/'sealed.json')))
    publish(OUT/'score_state.json',dict(phase='complete',n=60,pid=os.getpid()))


if __name__=='__main__':
    os.umask(0o077)
    assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
    score()

"""A separate CPU process for after-seal diagnostics. Does not replace official OCCT."""
import base64
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from bench_manifest import RUN,MAN,read,digest,lines
from iter2_joint import pin
from no_retrieval_axis_views import OUT,CACHE,synthetic,policy,state,CONTROL
from no_retrieval_mass import overlap
from no_retrieval_data64 import image
import no_retrieval_field_margin as fm
from no_retrieval_cavity_controls import specimen


def summarize(rows,reference='original'):
    rng=np.random.default_rng(42).integers(len(rows),size=(10000,len(rows)))
    z={}
    for method in rows[0]['values']:
        x=np.array([r['values'][method]['soft'] for r in rows])
        b=np.array([r['values'][reference]['soft'] for r in rows])
        v=np.array([r['values'][method]['ratio'] for r in rows])
        d=x-b
        z[method]=dict(soft=float(x.mean()),delta=float(d.mean()),ci95=np.quantile(d[rng].mean(1),[.025,.975]).tolist(),
             excess=int((v>1.5).sum()),short=int((v<2/3).sum()),wins=int((d>1.e-6).sum()),losses=int((d< -1.e-6).sum()))
    return z


def main():
    rec=read(OUT/'sealed.json')
    assert rec['protocol']==digest(OUT/'protocol.json')
    protocol=read(OUT/'protocol.json')
    assert all(digest(Path(s))==h for s,h in protocol['scripts'].items())
    assert digest(MAN/'image_dev.jsonl')==protocol['manifest'] and digest(CONTROL/'design.json')==protocol['data']
    rows=lines(MAN/'image_dev.jsonl')+synthetic()
    assert set(rec['rows'])=={q['id'] for q in rows} and len(rec['rows'])==96
    for i,k in rec['rows'].items():assert digest(CACHE/(i+'.npy'))==k['sha']
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={q['id']:q for q in lines(MAN/'bench_refs.jsonl') if q['split']=='dev'}
    assert set(refs)=={q['id'] for q in rows[:60]}
    tests=read(CONTROL/'design.json')['cases']
    fm.OUT=OUT
    b=fm.install()
    def score(j):
        row=rows[j]
        i=row['id']
        if i in refs:
            p=Path(refs[i]['step_path'])
            assert p.resolve()==Path('/data/lzh/rsi/readonly_eval/splits/dev_steps')/(i+'.step')
            assert digest(p)==refs[i]['step_sha256']
            m=b.sandbox_run(dict(step_b64=base64.b64encode(p.read_bytes()).decode()),timeout=145)
            tag='dev'
        else:
            case=tests[j-60]
            code,v=specimen(case['group'],case['larger_void'],case['axis'])
            m=b.sandbox_run(dict(exec_render=True,render_views=False,code=code,cand_timeout=90),timeout=145)['report']
            assert abs(m['volume']/v-1)<1e-6
            tag='xyz'[case['axis']]
        truth=fm.field(m,image(row)[1])
        obj=dict(id=i[:8],group=tag,values={})
        if truth is None or truth[1]>4:return obj
        x,err,vol=truth
        obj['framing_error']=err
        for key,q in policy(np.load(CACHE/(i+'.npy'),allow_pickle=False)).items():
            obj['values'][key]=dict(soft=overlap(q,x),ratio=float(q.sum()/vol))
        return obj
    with ThreadPoolExecutor(7) as pool:
        data=[]
        for r in pool.map(score,range(len(rows))):
            data.append(r)
            state('measure',n=len(data))
    sets={}
    for tag in ['dev','x','y','z']:
        valid=[r for r in data if r['group']==tag and r['values']]
        sets[tag]=dict(n=len(valid),arms=summarize(valid))
    dev=sets['dev']['arms']
    d=dev['conservative']
    pin(OUT/'details.json',data)
    pin(OUT/'summary.json',dict(groups=sets,details=digest(OUT/'details.json'),seal=digest(OUT/'sealed.json'),
         primary_pass=d['delta']>=.005 and d['ci95'][0]>0 and d['excess']<dev['original']['excess']))
    state('complete',n=len(rows))


if __name__=='__main__':main()

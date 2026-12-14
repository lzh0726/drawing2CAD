"""Independent rerender of dev programs. Do not change original votes or OCCT results."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import math
import os
import fcntl
import ast
import numpy as np
from bench_manifest import RUN, read, digest
from iter2_bank import OUT as B
from iter2_joint import pin, sha
from score_stage import p1

I=RUN/'iteration2'
D=B/'dev'
OUT=I/'repeat'


def one(task):
    sid,k,rep,code=task
    key=sha(code)
    path=OUT/'replays'/f'{key}_{rep}.json'
    if not path.exists():
        try:
            response=p1.bridge.sandbox_run(dict(exec_render=True,code=code,render_views=False,cand_timeout=90),timeout=130)
            if response.get('ok') and response['report']['valid_single']:
                g=response['report'];dims=g['dimensions']
                data=dict(ok=True,fill=g['volume']/math.prod(dims),dims=dims,faces=g['faces'])
            else:data=dict(ok=False)
        except p1.bridge.OCCTCandidateError:
            data=dict(ok=False)
        pin(path,data)
    return sid,k,read(path)


def main():
    src=I/'fill_candidates/sealed.json'
    assert digest(D/'sealed.json')==read(D/'report.json')['seal']
    first=read(src)
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),geometry=digest(src),input=digest(D/'sealed.json'),
          trials='second execution for each distinct valid program; two additional executions of selected programs',
          definition='any non-solid, topology face count change, or absolute fill or relative bbox change above .0001'))
    tasks={}
    chosen={}
    for row in read(D/'sealed.json'):
        sid=row['id']
        p=D/'blind'/(sid+'.json')
        assert digest(p)==row['sha']
        r=read(p)
        chosen[sid]=r['three']
        for k,code in r['codes'].items():
            old=first[sid][k]
            assert old['sha']==sha(code)
            if old['ok']:
                for i in range(1,4 if k==chosen[sid] else 2):
                    tasks[old['sha'],i]=(sid,k,i,code)
    results={}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for task,(sid,k,data) in zip(tasks,pool.map(one,tasks.values())):
            results[task]=data
    flags={}
    for (key,i),(sid,k,_,code) in tasks.items():
        x=first[sid][k]
        y=results[key,i]
        defect=(not y['ok'] or x['faces']!=y['faces'] or abs(x['fill']-y['fill'])>.0001
                or not np.allclose(x['dims'],y['dims'],rtol=.0001,atol=1.e-6))
        if defect:
            flags.setdefault(key,dict(id=sid,source=k,trial=[],methods=sorted({v.func.attr for v in ast.walk(ast.parse(code))
                          if isinstance(v,ast.Call) and isinstance(v.func,ast.Attribute)})))
            flags[key]['trial'].append(dict(rep=i,before=x,after=y))
    pin(OUT/'flags.json',flags)
    pin(OUT/'report.json',dict(cases=len(chosen),distinct=len({k for k,i in tasks}),new_runs=len(tasks),
          changed=len(flags),changed_winners=sum(first[i][k]['sha'] in flags for i,k in chosen.items()),
          fingerprint=digest(OUT/'flags.json')))


if __name__=='__main__':
    os.umask(0o077)
    os.nice(10)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()

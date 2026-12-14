"""Two interventions: re-rank the original candidates and re-synthesize candidates.
No score input to either pass. Keep p32 frozen for all arms including the original replay.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import fcntl,os,sys,subprocess,time,threading
import numpy as np
from bench_manifest import read,digest,publish
from iter2_joint import pin,sha
from no_retrieval_response import (OUT,MODES,REMAKE,policy,rows_and_records,grid_file,
    SOURCE,mass,choose,cp)
from no_retrieval_response_fields import datafile
from no_retrieval_programs import assemble
from no_retrieval_complex import make


def inputs():
    assert policy()==read(OUT/'protocol.json')
    rows,records=rows_and_records()
    ft=read(OUT/'fields.json')
    geo=read(OUT/'geometry.json')
    assert ft['order']==[r['id'] for r in rows] and set(geo['rows'])==set(ft['order'])
    assert ft['script']==digest(Path('no_retrieval_response_fields.py'))
    assert ft['protocol']==geo['protocol']==digest(OUT/'protocol.json')
    arr={}
    for k in ('original',*MODES,'median'):
        f=datafile(k)
        assert digest(f)==ft['fields'][k]
        arr[k]=np.load(f,mmap_mode='r',allow_pickle=False)
        assert arr[k].shape==(60,64,64,64)
    pin(OUT/'predict_policy.json',dict(source=digest(OUT/'protocol.json'),geometry=digest(OUT/'geometry.json'),
        fields=digest(OUT/'fields.json'),script=digest(Path(__file__)),scorer=digest(Path('no_retrieval_response_score.py')),
        comparisons='same candidate list and new p64+extra programs. Neither stage uses geometry labels.'))
    return rows,records,geo['rows'],arr


def rescore(older,grids,a,verify=False):
    low=a.reshape(32,2,32,2,32,2).mean((1,3,5))
    obs={'p32':older['p32']}
    for tag in ('p64','extra'):
        pool={}
        for k,m in older[tag]['pool'].items():
            rec=m.copy()
            if k!='C':
                grid=grids[m['sha']]
                rec['material']=mass.overlap(grid,low) if grid is not None else None
                if verify:
                    assert ((rec['material'] is None and m['material'] is None) or
                            abs(rec['material']-m['material'])<1.e-5)
            pool[k]=rec
        obs[tag]=dict(pool=pool,arms=older[tag]['arms'])
    return choose(obs)['union']


def fixed(rows,objects,geo,volumes):
    actual=read(SOURCE/'sealed.json')['rows']
    decisions={}
    for j,row in enumerate(rows):
        i=row['id']
        grids={}
        for s,h in geo[i].items():
            f=grid_file(i,s)
            assert digest(f)==h
            m=np.load(f,allow_pickle=False)
            grids[s]=m if m.size else None
        picks={k:rescore(objects[i],grids,x[j],k=='original') for k,x in volumes.items()}
        assert picks['original']==actual[i]['union']
        decisions[i]=picks
    pin(OUT/'fixed.json',dict(decisions=decisions,protocol=digest(OUT/'predict_policy.json')))


def remake(rows,obs,geo,fields):
    # Geometry on the first pass is identical to the corresponding cached item, including scale.
    original_grid=mass.grid
    local=threading.local()
    def reuse(worker,item,scale):
        if item['sha'] in local.cached:
            a=local.cached[item['sha']]
            assert np.isclose(local.span/item['span'],scale,rtol=1.e-10)
            return a if a.size else None
        return original_grid(worker,item,scale)
    mass.grid=reuse
    mass.OUT=OUT
    worker=mass.sandbox()
    sig=digest(OUT/'predict_policy.json')
    def one(j,k):
        row=rows[j]
        i=row['id']
        out=OUT/'blind'/k/(i+'.json')
        if not out.exists():
            fixed=obs[i]['p32']
            a,b=fixed['pool']['C'],fixed['pool']['anchored']
            local.span=cp.image_boxes(row['images'])[:,2:].max()
            assert digest(grid_file(i,b['sha']))==geo[i][b['sha']]
            local.cached={b['sha']:np.load(grid_file(i,b['sha']),allow_pickle=False)}
            g=fields[k][j]
            hi=assemble(row,g,worker,dict(C=a,anchored=b.copy()))
            extra=make(row,g,worker,fixed)
            choices=choose({'p32':fixed,'p64':hi,'extra':extra})
            tag,key=choices['union']
            chosen={'p32':fixed,'p64':hi,'extra':extra}[tag]['pool'][key]
            assert chosen['sha']==sha(chosen['code'])
            pin(out,dict(id=i,mode=k,policy=sig,choice=choices['union'],sha=chosen['sha'],
                p64=hi,extra=extra))
        r=read(out)
        assert r['policy']==sig and r['id']==i and r['mode']==k
        return k,i,digest(out)
    done={k:{} for k in REMAKE}
    with ThreadPoolExecutor(14) as pool:
        jobs=[pool.submit(one,j,k) for k in REMAKE for j in range(60)]
        for f in as_completed(jobs):
            k,i,h=f.result()
            done[k][i]=h
            publish(OUT/'reconstruct.json',dict(phase='predict',n={m:len(a) for m,a in done.items()},
                time=time.time(),pid=os.getpid()))
    assert all(len(a)==60 for a in done.values())
    pin(OUT/'sealed.json',dict(rows=done,protocol=sig,fixed=digest(OUT/'fixed.json')))


if __name__=='__main__':
    assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
    os.umask(0o077)
    with (OUT/'driver.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'sealed.json').exists():
            data=inputs()
            fixed(*data)
            remake(*data)
        if not (OUT/'summary.json').exists():
            subprocess.run([sys.executable,'-B','no_retrieval_response_score.py'],check=True)

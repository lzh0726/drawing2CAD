"""Re-run the exact Dev60 CAD contract with different material networks. Predictions only."""
import os,fcntl,time,sys
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from bench_manifest import RUN,MAN,digest,lines,publish,read
from iter2_joint import pin,sha
from no_retrieval_union import SOURCES,OUT as SOURCE,choose
from no_retrieval_fork import cp
import no_retrieval_mass as mass

ROOT=RUN/'no_retrieval'
OUT=ROOT/'dev_response_v1'
CACHE=Path('/data/lzh/cache/cad_evoopt_v1/no_retrieval/dev_response_v1')
REPLAY=ROOT/'material64_replay_v1'
DEPTH=ROOT/'material64_depth_v1'
MODES=('continued','thickness','adaptive','context','depth_loss','visibility')
REMAKE=('median','visibility','context','adaptive','continued')
MODULES=('no_retrieval_response no_retrieval_fit64 no_retrieval_depth_net no_retrieval_depth_data '
         'no_retrieval_mass no_retrieval_programs no_retrieval_complex no_retrieval_union no_retrieval_fork '
         'no_retrieval_extrude no_retrieval_revolve no_retrieval_layers no_retrieval_carve no_retrieval_datum '
         'iter2_rank iter2_wire center_probe geometry_sandbox/cad_worker_bridge geometry_sandbox/cad_worker_a6000').split()


def policy():
    return dict(n=60,dataset='Dev-Evolve 60',retrieval=False,manifest=digest(MAN/'image_dev.jsonl'),
        scripts={n:digest(Path(n+'.py')) for n in MODULES},
        parents=digest(SOURCE/'sealed.json'),training=[digest(p/'protocol.json') for p in (REPLAY,DEPTH)],
        fixed=list(MODES)+['median'],regenerate=list(REMAKE),
        median='coordinate-wise median of original, adaptive and visibility 64 fields. Original frozen p32 retained.',
        compare='Only per-case outputs from the original pipeline, no access to other designs. Replace p64 and extra branches only. Lock before OCCT.',
        primary='Reconstruct median vs original union. Norm gain >=.005, no decrease in Scale, Raw or valid_single, zero scoring timeouts and no loss >.08 where old >=.78.',
        controls='Rescore existing geometry only at first. Then compare independently regenerated p64+extra vs fixed. Also compare adaptive vs continued and visibility vs context.',
        analysis='All 60 paired, 10000 resamples, seed 42. No result changes the current independent 128 protocol.')


def rows_and_records():
    rows=lines(MAN/'image_dev.jsonl')
    assert len(rows)==60 and all(set(r)=={'images','id'} and len(r['images'])==8 for r in rows)
    ids={r['id'] for r in rows}
    assert len(ids)==60
    signed=read(SOURCE/'sealed.json')
    assert signed['script']==digest(Path('no_retrieval_union.py')) and set(signed['rows'])==ids
    obs={i:{} for i in ids}
    for tag,p in SOURCES.items():
        assert signed['parents'][tag]==digest(p/'sealed.json')
        sig=read(p/'sealed.json')
        plan=read(p/'protocol.json')
        assert sig['protocol']==digest(p/'protocol.json') and plan['retrieval'] is False
        assert plan['manifest']==digest(MAN/'image_dev.jsonl') and set(sig['rows'])==ids
        assert all(digest(Path(k))==v for k,v in plan.get('code',plan.get('scripts',{})).items())
        for i,h in sig['rows'].items():
            f=p/'blind'/(i+'.json')
            assert digest(f)==h
            obj=read(f)
            assert obj['id']==i and obj['protocol']==sig['protocol']
            assert all(m['sha']==sha(m['code']) for m in obj['pool'].values())
            obs[i][tag]=obj
    for i,rec in obs.items():
        assert choose(rec)['union']==signed['rows'][i]['union']
    return rows,obs


def progress(stage,**extra):
    publish(OUT/'progress.json',dict(phase=stage,pid=os.getpid(),time=time.time(),**extra))


def grid_file(i,s):return CACHE/'geometry'/i/(s+'.npy')


def save_array(path,arr):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as f:np.save(f,arr,allow_pickle=False)
    if not path.exists():tmp.replace(path)
    else:
        assert digest(tmp)==digest(path)
        tmp.unlink()


def prepare():
    rows,objects=rows_and_records()
    pin(OUT/'protocol.json',policy())
    mass.OUT=OUT
    bridge=mass.sandbox()
    def one(row):
        i=row['id']
        span=cp.image_boxes(row['images'])[:,2:].max()
        result={}
        for tag in ('p64','extra'):
            for key,m in objects[i][tag]['pool'].items():
                if key=='C' or m['sha'] in result:continue
                f=grid_file(i,m['sha'])
                if not f.exists():
                    v=mass.grid(bridge,m,span/m['span'])
                    if v is None:
                        assert m['material'] is None
                        v=np.empty(0,np.float32)
                    save_array(f,v)
                a=np.load(f,allow_pickle=False)
                assert (a.shape==(32,32,32) and m['material'] is not None) or (a.size==0 and m['material'] is None)
                result[m['sha']]=digest(f)
        return i,result
    locked={}
    with ThreadPoolExecutor(10) as pool:
        for job in as_completed([pool.submit(one,r) for r in rows]):
            i,m=job.result()
            locked[i]=m
            progress('original_geometry',n=len(locked))
    pin(OUT/'geometry.json',dict(protocol=digest(OUT/'protocol.json'),rows=locked,total=sum(map(len,locked.values()))))
    progress('geometry_ready',n=len(locked))


if __name__=='__main__':
    assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES') and sys.argv[1:]==[]
    os.umask(0o077)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
        if not (OUT/'geometry.json').exists():prepare()

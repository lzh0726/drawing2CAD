"""Training pairs only. Can two frozen material forecasts veto harmful three-axis stretches?"""
import os,fcntl,time
from pathlib import Path
import numpy as np
import torch
from bench_manifest import read,publish,digest
from iter2_joint import pin
from iter68_screen import setup,OUT as FIT,OLD,s,summary,aligned
from iter66_voted import predictors,apply,first

OUT=FIT.parent/'stretch_vote'
SOURCE='c7e697dc1364d840c8d8ffd632f95f71bc840341d96c33dd48250e36703e612c'


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def trio(row,grid,fit,index):
    old=grid[row['candidate']].astype(float)/255
    cut=apply(first(old,row['first']),row['same'])
    stretch=fit[index[row['q']]].astype(float)/255 if row['q'] in index else old
    return np.stack([old,cut,stretch])


def decide(pred):
    # Use the same 0.002 confidence margin as the earlier individual edits.
    single=np.min(pred[:,:,2]-pred[:,:,0],axis=1)>.002
    joint=np.min(pred[:,:,2]-pred[:,:,1],axis=1)>.002
    return np.stack([np.where(single,2,0),np.where(single&joint,2,1)],axis=1)


@torch.inference_mode()
def select(rows,grid,fit,index):
    net,other,table=predictors()
    photos=torch.from_numpy(s.features())
    chosen=[r for r in rows if r['q'] in index]
    plans={}
    for start in range(0,len(chosen),12):
        if start%240==0:state('choose',start)
        batch=chosen[start:start+12]
        x=photos[[v['q'] for v in batch]]
        variants=np.stack([trio(t,grid,fit,index) for t in batch])
        controls=[]
        for permuted in (False,True):
            h=s.train.lift(x,permuted=permuted)
            y=s.correct(net(h).sigmoid().numpy()*255,table).astype(float)/255
            z=other(h).sigmoid().numpy().astype(float)
            values=np.stack([s.train.agreement(p,variants) for p in (y,z)],axis=1)
            assert values.shape==(len(batch),2,3) and np.isfinite(values).all()
            controls.append(decide(values))
        for r,(choice,control) in zip(batch,zip(*controls),strict=True):
            plans[str(r['q'])]=[int(choice[0]),int(choice[1]),int(control[1])]
    assert len(plans)==len(index)
    pin(OUT/'blind.json',dict(protocol=digest(OUT/'protocol.json'),plans=plans))


def assess(rows,grid,fit,index):
    b=read(OUT/'blind.json')
    assert b['protocol']==digest(OUT/'protocol.json')
    plans=np.array([b['plans'].get(str(r['q']),[0,1,1]) for r in rows])
    metrics={}
    for start in range(0,len(rows),24):
        if start%480==0:state('compare',start)
        batch=rows[start:start+24]
        t=grid[[r['q'] for r in batch]].astype(float)/255
        x=np.stack([trio(r,grid,fit,index) for r in batch])
        for name,v in [('fixed',s.train.agreement(t,x)),('aligned',aligned(t,x))]:
            metrics.setdefault(name,[]).extend(v)
    report={}
    for name,matrix in metrics.items():
        a=np.array(matrix)
        old,cut,stretch=a.T
        solo,joint,control=np.take_along_axis(a,plans,axis=1).T
        assert abs(cut.mean()-read(OLD/'report.json')['metrics'][name]['over_original']['new'])<1.e-8
        assert abs(stretch.mean()-read(FIT/'report.json')['metrics'][name]['gain']['new'])<1.e-8
        report[name]=dict(solo=summary(old,solo),joint=summary(old,joint),over_cut=summary(cut,joint),
            over_shuffled=summary(control,joint),oracle_stretch=float(np.maximum(stretch-old,0).mean()),
            oracle_joint=float((a.max(1)-old).mean()))
    passed=all(r['joint']['delta']>=.010 and min(r[k]['ci95'][0] for k in ('joint','over_cut','over_shuffled'))>0
               for r in report.values())
    pin(OUT/'report.json',dict(status='completed',passed=bool(passed),n=len(rows),
        protocol=b['protocol'],blind=digest(OUT/'blind.json'),stretch_counts=np.sum(plans==2,0).tolist(),
        replaces_cut=sum(bool(r.get('extra')) and int(v)==2 for r,v in zip(rows,plans[:,1])),metrics=report))


def run():
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    state('verify')
    z=np.array([[[.5,.6,.65],[.4,.5,.51]],[[.5,.6,.65],[.4,.5,.45]],[[.5,.6,.65],[.4,.5,.35]]])
    assert decide(z).tolist()==[[2,2],[2,1],[0,1]]
    assert digest(FIT/'report.json')==SOURCE and digest(FIT/'blind.json')==read(FIT/'report.json')['blind']
    _,pairs,_=setup()
    rows=read(OLD/'blind.json')['rows']
    assert digest(s.LEARN/'split.json')=='3244c2818c01e429c34d1ca72a2b126f2955e6973609d926f5c0a54336aae8ed'
    split=read(s.LEARN/'split.json')
    assert {i for i,j in pairs}.isdisjoint(split['train']+split['check'])
    sealed=read(FIT/'blind.json')
    assert digest(FIT/'variants.npz')==sealed['cache'] and pairs==[(r['q'],r['candidate']) for r in sealed['rows']]
    with np.load(FIT/'variants.npz',allow_pickle=False) as z:
        fit=z['fit']
        index={i:k for k,i in enumerate(z['ids'].tolist())}
    assert len(index)==len(fit)==4494 and index.keys()=={r['q'] for r in sealed['rows'] if r['status']=='used'}
    pin(OUT/'protocol.json',dict(n=len(pairs),source=SOURCE,cut=digest(OLD/'report.json'),script=digest(Path(__file__)),
        scripts={k:digest(Path(k+'.py')) for k in ('iter68_screen','iter54_repeat','iter66_voted','iter39_align')},
        rule='Prefer the fitted candidate only if both forecasters increase soft IoU >.002 over both unchanged and voted cuts. Otherwise keep round 54.',
        gate='Both fixed and aligned soft-grid gain >=.010 over original and lower95 positive vs original, cuts and shuffled-view control. Training queries only.'))
    grid=np.load(s.NEW,mmap_mode='r',allow_pickle=False)
    if not (OUT/'blind.json').exists():select(rows,grid,fit,index)
    assess(rows,grid,fit,index)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(14)
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                state('completed',7714)
            except Exception:
                state('attention_required')
                raise

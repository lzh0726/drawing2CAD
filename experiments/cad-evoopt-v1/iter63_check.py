"""Check whether averaging before intersection explains underestimating real additions."""
import fcntl,os,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from bench_manifest import digest,read,publish
from iter2_joint import pin
from iter5_voxel import population,meshes,TRI
from iter55_cut import frame
from iter45_screen import NEW,features
from iter63_rays import check,estimate
from iter60_trial import OUT as TRIAL

OUT=TRIAL.parent/'peer_depth'
SEAL='b76642564240a2445ec68ed6223e1adbbc47034f8771d066d3aa016f691e5841'


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,at=time.time(),pid=os.getpid(),
            start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def prepare(cases):
    needed={j for _,r in cases for j in r['peers']}
    items,fit,_=population()
    assert needed<=set(fit)
    photos=features()
    grid=np.load(NEW,mmap_mode='r',allow_pickle=False)
    parts={}
    for j,blob in meshes(items,needed):
        center,_,volume,unit=frame(blob,photos[j,0],grid[j])
        v=np.frombuffer(blob,dtype=TRI,offset=84)['points'].astype(float)
        parts[j]=((v-center)/unit+16,volume/unit**3)
        if len(parts)%40==0:state('meshes',len(parts))
    assert parts.keys()==needed
    def task(pair):
        k,r=pair
        axes=[parts[j][0] for j in r['peers']]
        results=[estimate(axes,r['cuts'],parts[r['peers'][0]][1],sub) for sub in (8,16)]
        return dict(index=k,coarse=results[0][0],fine=results[1][0],odd=max(n for _,n in results))
    pred=[]
    with ThreadPoolExecutor(3) as p:
        for row in p.map(task,cases):
            pred.append(row)
            state('predict',len(pred))
    pin(OUT/'blind.json',dict(protocol=digest(OUT/'protocol.json'),predictions=pred))


def assess(cases):
    predictions=read(OUT/'blind.json')
    assert predictions['protocol']==digest(OUT/'protocol.json')
    hashes=read(TRIAL/'sealed.json')['rows']
    answers=[]
    for (k,r),p in zip(cases,predictions['predictions'],strict=True):
        f=TRIAL/'blind'/f'{k:03d}.json'
        assert digest(f)==hashes[k] and p['index']==k
        row=read(f)
        if 'actual_added' not in row:continue
        assert row['status'] in ('merged','added_volume') and row['applied']==len(r['cuts'])
        usable=p['odd']<=80 and abs(p['coarse']-p['fine'])<=.010
        answers.append(dict(**p,old=r['added'],actual=row['actual_added'],retained=row['status']=='merged',
            proposed=p['fine'] if usable else r['added'],usable=usable))
    assert len(answers)==77
    data=np.array([[v[k] for k in ('old','coarse','fine','proposed','actual')] for v in answers])
    assert np.isfinite(data).all()
    err=abs(data[:,:-1]-data[:,4:])
    retained=np.array([x['retained'] for x in answers])
    keep=err<=.02
    assert np.array_equal(retained,keep[:,0]) and retained.sum()==57
    stats={}
    for i,name in enumerate(['old','coarse','fine','proposed']):
        stats[name]=dict(mae=float(err[:,i].mean()),within=int(keep[:,i].sum()),
            rescued=int((keep[:,i]&~retained).sum()),lost=int((~keep[:,i]&retained).sum()))
    diff=err[:,0]-err[:,3]
    boot=diff[np.random.default_rng(42).integers(len(diff),size=(10000,len(diff)))].mean(1)
    ci=np.quantile(boot,[.025,.975]).tolist()
    a=stats['proposed']
    pin(OUT/'pairs.json',answers)
    pin(OUT/'report.json',dict(n=77,status='completed',scope=88,unmeasured=11,metrics=stats,
        mae_reduction=float(diff.mean()),ci95=ci,fallback=sum(not r['usable'] for r in answers),
        passed=bool(ci[0]>0 and a['rescued']>=10 and a['lost']<=2),
        seal=digest(OUT/'blind.json'),pairs=digest(OUT/'pairs.json'),protocol=predictions['protocol']))


def run():
    check()
    assert digest(TRIAL/'sealed.json')==SEAL
    assert digest(TRIAL/'protocol.json')==read(TRIAL/'sealed.json')['protocol']
    assert digest(NEW)=='5b9ef7f300be3c3034600f6abfd85e72212a0a73c0f656b70246cea8fc23f89a'
    p=read(TRIAL/'protocol.json')
    cases=[(k,v) for k,v in enumerate(p['sample']) if v['label']!='cut']
    assert len(cases)==88
    pin(OUT/'protocol.json',dict(source=SEAL,script=digest(Path(__file__)),
        scripts={s:digest(Path(s+'.py')) for s in ['iter63_rays','iter5_interval','iter55_cut','iter32_grid']},
        method='B and C excluding A integrated on common rays. Subtract saved cut masks. Depth axis shortest shared span. Compare 8 and 16 subrays per lateral dimension.',
        fallback='Old approximation if either has >80 odd rays or estimates disagree by >.010 of A.',
        gate='77 observed OCCT additions, 11 missing. Require lower95 MAE reduction positive, >=10 of 20 recovered, <=2 of 57 lost at unchanged .02 tolerance. Volume only, no target scores.'))
    if not (OUT/'blind.json').exists():prepare(cases)
    assess(cases)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(13)
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('verify')
                run()
                state('completed',77)
            except Exception:
                state('attention_required')
                raise

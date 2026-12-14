"""Compare exact predicted overlap against hard per-cell vetoes using only training triples."""
from pathlib import Path
import os,fcntl,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import iter45_screen as prev
from iter45_screen import LEARN,CAL,NEW,D,read,pin,digest,publish,edit,connected,visible,features
from iter46_exact import optimum
from iter14_rank import summary,PAIRS,NFIT
from iter45_bound import bounds

OUT=prev.OUT.parent/'slot_exact'


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def proposal(a,h,fg):
    box,before,after=optimum(a,h)
    if box is None or after<=before+.002:return None,False
    box=list(map(int,box))
    assert 0<bounds(a,box)<=.300001
    b=edit(a,box)
    if not connected(a>0) or not connected(b>0):return None,False
    # Let visibility veto the whole proposed edit, not each partially occupied voxel.
    removed=a-b
    return box,bool(np.sum(fg*removed)<.5*removed.sum())


def check():
    prev.check()
    a=np.zeros((32,32,32),dtype=float)
    a[4:24,4:24,10:16]=1
    b=edit(a,[8,8,0,13,13,32])
    for visible_mass,expected in [(0,True),(.75,False)]:
        box,ok=proposal(a,b,np.full_like(a,visible_mass))
        assert ok==expected and np.array_equal(edit(a,box),b)
    assert proposal(a,a,a)==(None,False)
    assert proposal(a,edit(a,[4,10,0,24,12,32]),a)==(None,False)


@torch.inference_mode()
def select(grid,pairs,table,pool):
    model=prev.Network()
    model.load_state_dict(torch.load(LEARN/'network.pt',weights_only=True,map_location='cpu'))
    model.eval()
    photos=torch.from_numpy(features())
    rows=[]
    for first in range(0,len(pairs),12):
        if first%600==0:state('predict',first)
        batch=pairs[first:first+12]
        occ=grid[batch[:,1]].astype('float64')/255
        def propose(swapped):
            x=prev.lift(photos[batch[:,0]],permuted=swapped)
            pred=prev.correct(model(x).sigmoid().numpy()*255,table).astype('float64')/255
            return list(pool.map(proposal,occ,pred,visible(x)))
        real=propose(False)
        negative=propose(True)
        for (q,j),(a,g),(n,h) in zip(batch,real,negative):
            rows.append(dict(q=int(q),candidate=int(j),plain=a,visible=a if g else None,shuffle=n,shuffle_visible=n if h else None))
    pin(OUT/'blind.json',dict(protocol=digest(OUT/'protocol.json'),rows=rows))


def verify(a,t):
    return np.minimum(a,t).sum(dtype=float)/np.maximum(a,t).sum(dtype=float)


def evaluate(triple):
    a,t,row=triple
    box,before,oracle=optimum(a,t)
    assert abs(verify(a,t)-before)<1.e-8
    if box is not None:
        assert abs(verify(edit(a,box),t)-oracle)<1.e-8
    out=[before,oracle]
    for k in ('plain','visible','shuffle','shuffle_visible','former'):
        score=verify(edit(a,row[k]),t)
        assert score<=oracle+1.e-7
        out.append(score)
    return out


def assess(pairs,grid,prior,pool):
    frozen=read(OUT/'blind.json')
    rows=frozen['rows']
    assert frozen['protocol']==digest(OUT/'protocol.json')
    assert [[r['q'],r['candidate']] for r in rows]==pairs.tolist()
    for row,old in zip(rows,prior):row['former']=old['visible']
    results=[]
    for i in range(0,len(rows),48):
        if i%1200==0:state('evaluate',i)
        z=rows[i:i+48]
        data=[(grid[r['candidate']].astype('float64')/255,grid[r['q']].astype('float64')/255,r) for r in z]
        results.extend(pool.map(evaluate,data))
    values=np.asarray(results).T
    assert np.isfinite(values).all() and len(results)==7714
    base,oracle,plain,vis,neg,alt,former=values
    prev_score=read(prev.OUT/'report.json')['metrics']['visible']
    assert abs(base.mean()-prev_score['old'])<1.e-8 and abs(former.mean()-prev_score['new'])<1.e-8
    stats={k:summary(base,v) for k,v in zip(('upper','plain','visible','shuffle','shuffle_visible','former'),values[1:])}
    controls=dict(over_shuffle=summary(neg,plain),over_former=summary(former,plain),guard_on=summary(plain,vis))
    count={k:sum(row[k] is not None for row in rows) for k in ('plain','visible','shuffle','shuffle_visible')}
    ok=(stats['plain']['delta']>=.010 and stats['plain']['ci95'][0]>0 and
        controls['over_shuffle']['ci95'][0]>0 and controls['over_former']['ci95'][0]>0)
    pin(OUT/'report.json',dict(status='completed',n=len(base),passed=bool(ok),protocol=frozen['protocol'],
        blind=digest(OUT/'blind.json'),metrics=stats,controls=controls,changed=count))


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    state('verify')
    check()
    r=read(prev.OUT/'report.json')
    assert not r['passed'] and r['protocol']==digest(prev.OUT/'protocol.json') and r['blind']==digest(prev.OUT/'blind.json')
    cfg=read(prev.OUT/'protocol.json')
    assert all(digest(Path(k))==h for k,h in cfg['scripts'].items())
    assert digest(CAL/'report.json')==cfg['calibration'] and digest(CAL/'table.json')==read(CAL/'report.json')['table']
    assert digest(NEW)==read(D/'report.json')['grid']['grid'] and digest(LEARN/'network.pt')==cfg['image_model']
    prev_rows=read(prev.OUT/'blind.json')['rows']
    pairs=np.array([[z['q'],z['candidate']] for z in prev_rows])
    assert digest(PAIRS/'neighbors.json')==read(PAIRS/'report.json')['neighbors']
    groups=np.array(read(PAIRS/'neighbors.json'))
    assert np.array_equal(pairs,groups[:NFIT][np.isin(groups[:NFIT,0],pairs[:,0]),:2]) and len(pairs)==7714
    assert not np.isin(pairs,groups[NFIT:,0]).any()
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),optimizer=digest(Path('iter46_exact.py')),
        bound=digest(Path('iter45_bound.py')),source=digest(prev.OUT/'report.json'),
        objective='One through slot in 32-grid, both sides 2..31, removed material 1..30 percent. Maximize predicted min/max IoU. Require >.002 predicted gain and one connected component.',
        controls='Same cut with two-pair projection mass veto. Camera permutation. Max possible grid score regardless of connectivity after sealing.',
        gate='Plain gain >=.010 lower95 positive, also lower95 positive vs camera shuffle and previous protected. No automatic promotion.'))
    grid=np.load(NEW,mmap_mode='r',allow_pickle=False)
    with ThreadPoolExecutor(max_workers=6) as pool:
        if not (OUT/'blind.json').exists():
            select(grid,pairs,np.asarray(read(CAL/'table.json')['values']),pool)
        assess(pairs,grid,prev_rows,pool)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(15)
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                state('completed',7714)
            except Exception:
                state('attention_required')
                raise

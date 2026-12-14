"""Fit-only through-slot screen. Freeze proposals before checking any target occupancy."""
import os,fcntl,time
from pathlib import Path
import numpy as np
import torch
from numba import njit
from bench_manifest import read,digest,publish
from iter2_joint import pin
from iter14_rank import PAIRS,NFIT,summary,features
from iter14_hull import OPPOSITE
from iter32_grid import agreement
from iter32_lift import lift
from iter32_net import Network
from iter36_confirm import LEARN,NEW,OUT as D
from iter39_replay import OUT as AUX
from iter41_half import correct,OUT as CAL
from iter45_slot import propose

OUT=LEARN.parent/'slot_screen'
ARMS=('visible','predicted','permuted')


def state(phase,n=0):
    publish(OUT/'state.json',dict(pid=os.getpid(),phase=phase,n=n,at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


@njit
def connected(a):
    a=a.copy()
    ids=np.flatnonzero(a)
    if not len(ids):return False
    todo=[ids[0]]
    a.flat[ids[0]]=False
    visited=0
    while todo:
        i=todo.pop()
        visited+=1
        x,y,z=i//1024,i//32%32,i%32
        for d in (-1,1):
            for j in range(3):
                u,v,w=x+d*(j==0),y+d*(j==1),z+d*(j==2)
                if 0<=u<32 and 0<=v<32 and 0<=w<32 and a[u,v,w]:
                    a[u,v,w]=False
                    todo.append(u*1024+v*32+w)
    return visited==len(ids)


def safe(occ,hint):
    box=propose(occ,hint)
    if box is None:return None
    a=occ>0
    b=a.copy()
    b[tuple(slice(i,j) for i,j in zip(box[:3],box[3:]))]=False
    if not connected(b) or not connected(a):return None
    return list(box)


def edit(occ,box):
    a=occ.copy()
    if box is not None:
        a[tuple(slice(i,j) for i,j in zip(box[:3],box[3:]))]=0
    return a


def visible(x):
    # Foreground support in the second most empty independent projection.
    m=x[:,::3]
    paired=.5*(m[:,:4]+m[:,OPPOSITE])
    return paired.kthvalue(2,dim=1).values.numpy()


def check():
    line=np.zeros((32,32,32),bool)
    assert not connected(line)
    line[0,0,31]=line[0,1,0]=True
    assert not connected(line)
    line[0,:2,:]=True
    assert connected(line)
    x=torch.ones(1,24,2,2,2)
    x[:,0]=x[:,OPPOSITE[0]*3]=0
    assert visible(x).min()==1
    x[:,3]=x[:,OPPOSITE[1]*3]=0
    assert visible(x).max()==0
    a=np.zeros((32,32,32))
    a[4:24,4:24,10:16]=1
    b=edit(a,[8,8,0,13,13,32])
    assert np.array_equal(edit(a,safe(a,b)),b)
    assert safe(a,edit(a,[4,10,0,24,12,32])) is None
    assert safe(a,a) is None


@torch.inference_mode()
def select(pairs,grid,table):
    net=Network()
    net.load_state_dict(torch.load(LEARN/'network.pt',map_location='cpu',weights_only=True))
    net.eval()
    x=torch.from_numpy(features())
    rows=[]
    for start in range(0,len(pairs),12):
        if start%600==0:state('propose',start)
        batch=pairs[start:start+12]
        views=x[batch[:,0]]
        v=lift(views)
        def estimate(z):return correct(net(z).sigmoid().numpy()*255,table)/255.
        pred=estimate(v)
        swapped=lift(views,permuted=True)
        shuffled=np.maximum(estimate(swapped),visible(swapped))
        protected=np.maximum(pred,visible(v))
        for j,(query,near) in enumerate(batch):
            a=grid[near].astype('f')/255.
            rows.append(dict(q=int(query),candidate=int(near),visible=safe(a,protected[j]),
                predicted=safe(a,pred[j]),permuted=safe(a,shuffled[j])))
    pin(OUT/'blind.json',dict(protocol=digest(OUT/'protocol.json'),rows=rows))


def score(pairs,grid):
    receipt=read(OUT/'blind.json')
    assert receipt['protocol']==digest(OUT/'protocol.json')
    rows=receipt['rows']
    assert [[r['q'],r['candidate']] for r in rows]==pairs.tolist()
    scores=[]
    for start in range(0,len(rows),24):
        if start%1200==0:state('diagnostic',start)
        batch=rows[start:start+24]
        target=grid[[r['q'] for r in batch]]
        neighbors=[]
        for j,row in enumerate(batch):
            a=grid[row['candidate']]
            oracle=safe(a.astype('f')/255.,target[j].astype('f')/255.)
            neighbors.append([a]+[edit(a,row[k]) for k in ARMS]+[edit(a,oracle)])
        scores.append(agreement(target,np.array(neighbors)))
    base,real,net,neg,truth=np.concatenate(scores).T
    out={k:summary(base,v) for k,v in zip((*ARMS,'truth_guided'),(real,net,neg,truth))}
    changed={k:sum(r[k] is not None for r in rows) for k in ARMS}
    comparison=summary(neg,real)
    ok=(out['visible']['delta']>=.010 and out['visible']['ci95'][0]>0 and comparison['ci95'][0]>0)
    pin(OUT/'report.json',dict(status='completed',passed=bool(ok),n=len(rows),eligible_before=7985,
         protocol=receipt['protocol'],blind=digest(OUT/'blind.json'),metrics=out,changed=changed,versus_shuffled=comparison))


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    state('preflight')
    check()
    r=read(AUX/'report.json')
    assert r['status']=='completed' and r['signals']==digest(AUX/'signals.npz')
    assert read(CAL/'report.json')['passed'] and digest(CAL/'table.json')==read(CAL/'report.json')['table']
    assert read(D/'report.json')['grid']['grid']==digest(NEW)
    fit=read(LEARN/'fit.json')
    assert fit['weights']==digest(LEARN/'network.pt') and fit['split']==digest(LEARN/'split.json')==read(CAL/'table.json')['split']
    assert digest(PAIRS/'neighbors.json')==read(PAIRS/'report.json')['neighbors']
    groups=np.array(read(PAIRS/'neighbors.json'))
    with np.load(AUX/'signals.npz',allow_pickle=False) as z:
        eligible=z['queries'][z['valid']]
    p=groups[:NFIT]
    pairs=p[np.isin(p[:,0],eligible),:2]
    assert len(pairs)==len(eligible)==7714 and np.array_equal(pairs[:,0],eligible)
    split=read(LEARN/'split.json')
    assert not np.isin(eligible,split['train']+split['check']).any()
    assert not np.isin(pairs,groups[NFIT:,0]).any()
    pin(OUT/'protocol.json',dict(scope='7714 complete fitting queries, first image neighbor. No query grid before blind file. Soft grid IoU only.',
        original=r['signals'],calibration=digest(CAL/'report.json'),image_model=fit['weights'],
        scripts={n:digest(Path(n)) for n in ['iter45_screen.py','iter45_slot.py','iter41_half.py','iter32_lift.py']},
        rule='Single through cut, 1 to 30 percent, predicted residual plus veto if fewer than two opposing view pairs support vacancy; preserve one 6-connected component.',
        controls='Model alone, permuted cameras with same veto, truth-guided cut after sealing. No veto on model-only or truth.',
        gate='Mean soft grid IoU >= baseline+.010 with positive lower95 and positive lower95 vs shuffled. No automatic deployment.'))
    grid=np.load(NEW,mmap_mode='r',allow_pickle=False)
    if not (OUT/'blind.json').exists():select(pairs,grid,np.array(read(CAL/'table.json')['values']))
    score(pairs,grid)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(15)
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as h:
        fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                state('completed',7714)
            except Exception:
                state('attention_required')
                raise

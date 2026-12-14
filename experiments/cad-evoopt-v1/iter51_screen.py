"""One local boolean edit, using two frozen predictions and no query geometry in selection."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os,time,fcntl
import numpy as np
import torch
from iter49_compare import OUT as SOURCE,MODEL,NEW,D,read,pin,digest,publish,features,train,connected,summary,prior
from iter45_screen import LEARN,CAL,correct
from iter39_align import aligned
from iter51_box import edit,optimize

OUT=SOURCE.parent/'local_csg'


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,at=time.time(),pid=os.getpid(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def change(a,op):
    return a if op is None else edit(a,op[1],op[0])


def options(args):
    a,p,q=args
    if not connected(a>0):return None,None
    proposals=[]
    for add in (False,True):
        hint=np.minimum(p,q) if add else np.maximum(p,q)
        box,old,new=optimize(a,hint,add)
        if not box or new<=old+.002:continue
        op=(add,list(map(int,box)))
        b=change(a,op)
        if not connected(b>0):continue
        assert .01-1.e-7<=abs(b.sum()/a.sum()-1)<=.30+1.e-7
        gain=min(prior.verify(b,h)-prior.verify(a,h) for h in (p,q))
        if gain>.002:proposals.append((gain,op))
    cut=next((op for g,op in proposals if not op[0]),None)
    return max(proposals,key=lambda x:x[0])[1] if proposals else None,cut


def check():
    a=np.zeros((32,32,32))
    a[4:28,4:28,4:28]=1
    h=a.copy()
    h[7:19,7:19,16:28]=0
    op,cut=options((a,h,h))
    assert op==cut and not op[0] and np.array_equal(change(a,op),h)
    op,cut=options((h,a,a))
    assert cut is None and op[0] and np.array_equal(change(h,op),a)
    assert options((a,h,a))==(None,None) and options((h,h,a))==(None,None)
    b=a.copy()
    b[14:18]=0
    assert options((a,b,b))==(None,None)


@torch.inference_mode()
def select(grid,pairs,pool):
    def model(path):
        net=train.Network()
        net.load_state_dict(torch.load(path/'network.pt',weights_only=True,map_location='cpu'))
        return net.eval()
    earlier,current=model(LEARN),model(MODEL)
    table=np.array(read(CAL/'table.json')['values'])
    photos=torch.from_numpy(features())
    rows=[]
    for start in range(0,len(pairs),12):
        if start%600==0:state('predict',start)
        p=pairs[start:start+12]
        a=grid[p[:,1]].astype('float64')/255
        def choices(swapped):
            x=train.lift(photos[p[:,0]],permuted=swapped)
            v=correct(earlier(x).sigmoid().numpy()*255,table).astype('float64')/255
            w=current(x).sigmoid().numpy().astype('float64')
            assert np.isfinite(v).all() and np.isfinite(w).all()
            return list(pool.map(options,zip(a,v,w)))
        for (i,j),(op,cut),(shuffled,_) in zip(p,choices(False),choices(True)):
            rows.append(dict(q=int(i),candidate=int(j),op=op,cut=cut,shuffled=shuffled))
    pin(OUT/'blind.json',dict(rows=rows,protocol=digest(OUT/'protocol.json')))


def assess(pairs,grid,previous):
    locked=read(OUT/'blind.json')
    rows=locked['rows']
    assert locked['protocol']==digest(OUT/'protocol.json')
    assert [[r['q'],r['candidate']] for r in rows]==pairs.tolist()
    raw=[]
    centered=[]
    for start in range(0,len(rows),24):
        if start%1200==0:state('audit',start)
        p=pairs[start:start+24]
        a,t=[grid[v].astype('float64')/255 for v in [p[:,1],p[:,0]]]
        r=rows[start:start+len(p)]
        def arm(key):return np.stack([change(z,y[key]) for z,y in zip(a,r)])
        chosen,cut,swapped=map(arm,['op','cut','shuffled'])
        old=np.stack([prior.edit(z,y['plain']) for z,y in zip(a,previous[start:start+len(p)])])
        raw.extend(train.agreement(t,np.stack([a,chosen,cut,swapped,old],axis=1)))
        centered.extend(aligned(t,np.stack([a,chosen,swapped],axis=1)))
    b,n,c,s,f=np.asarray(raw).T
    x,y,z=np.asarray(centered).T
    assert len(raw)==7714 and np.isfinite(raw).all() and np.isfinite(centered).all()
    assert abs(f.mean()-read(prior.OUT/'report.json')['metrics']['plain']['new'])<1.e-8
    m=dict(fixed=summary(b,n),aligned=summary(x,y),cut=summary(b,c),versus_cut=summary(c,n),
        versus_former=summary(f,n),versus_shuffle=summary(s,n),aligned_vs_shuffle=summary(z,y))
    ok=all(m[k]['delta']>=.010 and m[k]['ci95'][0]>0 for k in ('fixed','aligned'))
    ok=ok and all(m[k]['ci95'][0]>0 for k in ('versus_shuffle','aligned_vs_shuffle','versus_former'))
    arms={}
    for add,label in [(True,'add'),(False,'cut')]:
        keep=np.array([r['op'] is not None and r['op'][0]==add for r in rows])
        arms[label]=dict(count=int(keep.sum()),wins=int(((n-b>1.e-6)&keep).sum()),
            losses=int(((n-b< -1.e-6)&keep).sum()),net=float(((n-b)*keep).mean()),
            aligned_net=float(((y-x)*keep).mean()))
    pin(OUT/'report.json',dict(n=len(rows),status='completed',passed=bool(ok),metrics=m,
        actions=arms,blind=digest(OUT/'blind.json'),protocol=locked['protocol']))


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    state('verify')
    check()
    assert digest(SOURCE/'report.json')=='d70f13232d7d586dd1169032c04a3edf1170a9fe984164ecb6cc0a2c71768ee0'
    assert digest(prior.OUT/'report.json')=='0f4831c20eb1e3c94d13de7781a713f57a056506e7eb01305679e61f81a622f3'
    assert digest(LEARN/'network.pt')=='f8dcc27546e9d4735c80868bc96424202e91f196be5de133461f6826571ad18e'
    assert digest(MODEL/'network.pt')=='de9dd222c6900ab12bae84bbb0983f98a619e52aafd63f559ab4981633a67d88'
    assert digest(CAL/'table.json')=='238d95a7f1db88e834bfd257a029940c48438ecaef54468e7eed0b1d19be6dcc'
    assert digest(NEW)==read(D/'report.json')['grid']['grid']
    assert digest(prior.OUT/'blind.json')==read(prior.OUT/'report.json')['blind']
    assert digest(SOURCE/'blind.json')==read(SOURCE/'report.json')['blind']
    prev=read(prior.OUT/'blind.json')['rows']
    pairs=np.array([[r['q'],r['candidate']] for r in prev])
    assert len(pairs)==7714 and pairs.tolist()==[[r['q'],r['candidate']] for r in read(SOURCE/'blind.json')['rows']]
    pin(OUT/'protocol.json',dict(scripts={k:digest(Path(k)) for k in ('iter51_screen.py','iter51_box.py','iter39_align.py','iter41_half.py','iter45_screen.py')},
        source=digest(SOURCE/'report.json'),population='Fixed 7714 fit queries, first neighbour. No held labels.',
        search='One bounded local cuboid. Cut uses maximum occupancy; fill uses minimum. Both models must improve by >.002. Keep highest minimum gain. Connected before and after.',
        gate='Both grid gains >=.010, positive lower95 vs unchanged and scrambled; fixed also lower95 positive against round 46.'))
    grid=np.load(NEW,mmap_mode='r',allow_pickle=False)
    with ThreadPoolExecutor(max_workers=5) as pool:
        if not (OUT/'blind.json').exists():select(grid,pairs,pool)
    assess(pairs,grid,prev)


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

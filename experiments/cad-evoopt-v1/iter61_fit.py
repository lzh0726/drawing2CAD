"""Directly estimate expected removed and missing mass. CPU on training-only pairs."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fcntl,hashlib,os,time
import numpy as np
import torch
from iter45_screen import NEW,LEARN,features,agreement,connected
from iter59_combo import registered,mix,summary,aligned,publish,pin,digest,read,OUT as PRIOR
from iter61_pair import model,inputs,objective,proposals,apply,check

OUT=PRIOR.parent/'conditional_cut'
BATCH=12
TEST=1536
CONTROLS=['real','wrong_camera','no_difference']
ARMS=['unchanged','old_cut','old_both','single','repeat','both','wrong_camera','no_difference','wrong_both']


def state(phase,n=0,**extra):
    publish(OUT/'state.json',dict(phase=phase,n=n,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**extra))


def partition(pairs,photos):
    f=[hashlib.sha256(x.tobytes()).digest() for x in photos]
    prior=read(LEARN/'split.json')
    other={f[v] for v in pairs[:,1:].ravel()}|{f[v] for v in prior['train']+prior['check']}
    dup=Counter(f[q] for q in pairs[:,0])
    seen={r['q'] for k in ('cut_trials','peer_physical') for r in read(OUT.parent/k/'protocol.json')['sample']}
    eligible=[j for j,(q,*_) in enumerate(pairs) if q not in seen and dup[f[q]]==1 and f[q] not in other]
    assert len(eligible)==2694 and len(seen)==192
    test=np.random.default_rng(42).choice(eligible,TEST,replace=False)
    fit=np.setdiff1d(np.arange(len(pairs)),test)
    assert len(fit)==6178 and not np.isin(pairs[test,0],pairs[fit]).any()
    keys={f[q] for q in pairs[test,0]}
    assert len(keys)==TEST and keys.isdisjoint(other|{f[q] for q in pairs[fit,0]})
    return fit,test


def train(p,photos,grid):
    torch.manual_seed(42)
    m=model()
    opt=torch.optim.AdamW(m.parameters(),lr=.003)
    steps=5*((len(p)+BATCH-1)//BATCH)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0003)
    rng=np.random.default_rng(42)
    loss_curve=[]
    n=0
    for epoch in range(5):
        z=rng.permutation(len(p))
        total=0.
        for i in range(0,len(z),BATCH):
            q,a=p[z[i:i+BATCH],:2].T
            peer=torch.from_numpy(grid[a]).float()/255
            y=torch.from_numpy(grid[q]).float()/255
            opt.zero_grad(set_to_none=True)
            loss=objective(m(inputs(photos[q],photos[a],peer)),peer,y)
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            total+=loss.item()*len(a)
            n+=1
            if n==1 or n%25==0:state('fit',n,steps=steps,loss=loss.item(),epoch=epoch+1)
        loss_curve.append(total/len(p))
    assert n==steps and all(torch.isfinite(x).all() for x in m.parameters())
    dst=OUT/'network.pt'
    assert not dst.exists()
    tmp=OUT/'network.pending'
    torch.save(m.state_dict(),tmp)
    tmp.replace(dst)
    pin(OUT/'fit.json',dict(protocol=digest(OUT/'protocol.json'),weights=digest(dst),steps=n,curve=loss_curve))
    return m.eval()


@torch.inference_mode()
def propose(m,p,photos,grid):
    records=[]
    with ThreadPoolExecutor(4) as pool:
        for i in range(0,len(p),BATCH):
            q,a=p[i:i+BATCH,:2].T
            peer=grid[a].astype(float)/255
            v=torch.from_numpy(peer).float()
            block=[dict(q=int(j),peer=int(k)) for j,k in zip(q,a)]
            for key in CONTROLS:
                z=m(inputs(photos[q],photos[a],v,key)).sigmoid().numpy().astype(float)
                assert np.isfinite(z).all()
                for r,boxes in zip(block,pool.map(proposals,zip(peer,z[:,0],z[:,1])),strict=True):
                    r[key]=boxes
            records.extend(block)
            if i%120==0:state('select',len(records))
    pin(OUT/'blind.json',dict(fit=digest(OUT/'fit.json'),rows=records))


def compare(peers,original,record):
    a=peers[0]
    old,fill,combined,_=mix(peers,original)
    def supplement(boxes,cut):
        v=apply(fill,boxes)
        if np.abs(v-a).sum()>.3000001*a.sum() or not connected(v>0):return cut
        return v
    real,wrong,neutral=[apply(a,record[k]) for k in CONTROLS]
    return [a,old,combined,apply(a,record['real'][:1]),real,supplement(record['real'],real),
            wrong,neutral,supplement(record['wrong_camera'],wrong)]


def assess(p,old,grid):
    seal=read(OUT/'blind.json')
    assert seal['fit']==digest(OUT/'fit.json') and len(seal['rows'])==len(p)==TEST
    fixed,scaled=[],[]
    for i in range(0,len(p),BATCH):
        b=slice(i,i+BATCH)
        m=[]
        for (q,*refs),v,r in zip(p[b],old[b],seal['rows'][b],strict=True):
            assert q==r['q']==v['q'] and refs[0]==r['peer']==v['candidate']
            m.append(compare(grid[refs].astype(float)/255,v,r))
        t=grid[p[b,0]].astype(float)/255
        m=np.array(m)
        assert np.all(m.sum((2,3,4))>0)
        fixed.extend(agreement(t,m))
        scaled.extend(np.column_stack([aligned(t,m[:,k:k+3]) for k in (0,3,6)]))
        if i%240==0:state('assess',i)
    metrics={}
    passed=True
    for key,vals in [('fixed',fixed),('aligned',scaled)]:
        v=np.asarray(vals)
        assert v.shape==(TEST,len(ARMS)) and np.isfinite(v).all() and v.min()>=0 and v.max()<1.000001
        def contrast(src,dest):return summary(v[:,ARMS.index(src)],v[:,ARMS.index(dest)])
        main={k:contrast(k,'repeat') for k in ['unchanged','old_cut','wrong_camera','single','no_difference']}
        both={k:contrast(k,'both') for k in ['unchanged','old_both','wrong_both']}
        metrics[key]=dict(means=dict(zip(ARMS,v.mean(0).tolist())),repeat=main,combined=both)
        passed &= (main['unchanged']['delta']>=.010 and min(main[t]['ci95'][0] for t in ('unchanged','old_cut','wrong_camera'))>0
                   and both['old_both']['ci95'][0]>0 and both['wrong_both']['ci95'][0]>0)
    counts={k:[sum(len(r[k])==j for r in seal['rows']) for j in range(4)] for k in CONTROLS}
    pin(OUT/'report.json',dict(status='completed',n=TEST,passed=bool(passed),metrics=metrics,counts=counts,
        fit=read(OUT/'fit.json'),protocol=digest(OUT/'protocol.json'),blind=digest(OUT/'blind.json')))


def run():
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    state('verify')
    check()
    assert digest(PRIOR/'report.json')=='14c808493fcdf63cf6a9a2750a1a7d8e9c29c3a7d9874c7bf20bdfeefafbbe95'
    pairs,rows=registered()
    ff=features()
    fingerprint=hashlib.sha256(memoryview(ff)).hexdigest()
    assert fingerprint=='81cf05a919635859749e42666d83f3e03143aa7b1e6ded8bb073dd513bda5c2d'
    fit,test=partition(pairs,ff)
    pin(OUT/'protocol.json',dict(photos=fingerprint,grid=digest(NEW),scripts={v:digest(Path(v+'.py')) for v in
        ('iter61_fit','iter61_pair','iter59_combo','iter58_bound','iter54_repeat','iter46_exact','iter32_lift','iter32_net','iter39_align')},
        fit=pairs[fit,0].tolist(),test=pairs[test,0].tolist(),query_sha_overlap=0,arms=ARMS,
        scope='Internal training population. Query views unique among all pairs, absent from all three retrieved shape slots and prior network partitions. Exclude 192 earlier OCCT queries.',
        policy='AdamW .003 cosine to .0003, seed 42, 5 epochs, batch 12. Freeze before checking held occupancy. Require 0.002 estimated gain per cut, 1-30 percent removal and >=70 percent retention, connected.',
        gate='Both proxies need repeat minus first >=.010 and positive lower95 vs first, previous cuts, wrong camera. With fill also require positive lower95 vs previous combined and wrong camera combined. No release.'))
    grid=np.load(NEW,mmap_mode='r',allow_pickle=False)
    photos=torch.from_numpy(ff)
    state('fit',steps=2575)
    m=train(pairs[fit],photos,grid)
    propose(m,pairs[test],photos,grid)
    assess(pairs[test],[rows[i] for i in test],grid)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(13)
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'protocol.json').exists():
            try:
                run()
                state('completed',TEST)
            except Exception:
                state('attention_required')
                raise

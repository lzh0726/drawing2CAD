"""Paired train-only comparison: add material seen in both peers, then apply locked cuts."""
from pathlib import Path
import fcntl,os,time
import numpy as np
from iter45_screen import NFIT,PAIRS,AUX,connected,NEW,D,LEARN,agreement
from iter53_cut import pin,digest,read,publish,bound,summary,aligned
from iter58_bound import OUT as E,registered,choices
import iter54_repeat as prev
import torch

OUT=prev.OUT.parent/'protected_fill'
SOURCE='97e8b1c4217b65045c6103e16ec5f84971b8b827bd6f4b306922e37f61108a19'
NAMES=('first','cut','fill','protected','unprotected','shuffled','no_cut_only','approved','joint')


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,at=time.time(),pid=os.getpid(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def mix(peers,r):
    a,b,c=peers
    old=prev.apply(prev.first(a,r['first']),r['same'])
    fill=choices(peers)[4]
    if not r.get('extra'):
        assert np.array_equal(old,a)
        return old,fill,fill,fill
    safe=prev.apply(prev.vote(fill,r['first']),r['same'])
    unsafe=np.maximum(old,np.minimum(b,c)) if np.any(fill>a) else old
    # Compare against the initial part, counting both added and removed mass.
    def check(v):
        if np.sum(np.abs(v-a))>.3000001*a.sum() or not connected(v>0):return old
        return v
    safe=check(safe)
    assert np.all(safe>=old) and np.all(safe[old<a]==0)
    return old,fill,safe,check(unsafe)


def check():
    a=np.zeros((32,)*3)
    a[3:29,3:26,4:28]=1.
    b=a.copy()
    b[3:29,26:29,4:28]=1.
    spec=[3,20,0,8,32,32]
    r=dict(first=[spec,spec],extra=True,same=[])
    old,fill,safe,unsafe=mix([a,b,b],r)
    assert np.array_equal(fill,b) and np.array_equal(safe,prev.prior.edit(b,spec))
    assert unsafe.sum()>safe.sum() and np.array_equal(old,prev.prior.edit(a,spec))
    assert np.array_equal(mix([a,b,a],r)[2],old)
    assert np.array_equal(mix([a,b,b],dict(first=[],same=[]))[2],b)


def swap(pairs):
    rng=np.random.default_rng(42)
    for _ in range(128):
        o=rng.permutation(len(pairs))
        if not np.any(o==np.arange(len(pairs))) and not (pairs[o,2:]==pairs[:,0:1]).any():return o
    raise ValueError('Found no derangement')


def batch(grid,pairs,rows,shuffled):
    peers=grid[pairs[:,1:]].astype(float)/255
    random=grid[shuffled[:,2:]].astype(float)/255
    data=[]
    for x,r,alt in zip(peers,rows,random,strict=True):
        old,fill,safe,unsafe=mix(x,r)
        perm=mix([x[0],*alt],r)[2]
        data.append([x[0],old,fill,safe,unsafe,perm,old if r.get('extra') else fill])
    return np.asarray(data),peers


@torch.inference_mode()
def choose(pairs,rows,grid,other):
    s=prev.s
    table=np.array(read(s.CAL/'table.json')['values'])
    assert digest(s.CAL/'table.json')=='238d95a7f1db88e834bfd257a029940c48438ecaef54468e7eed0b1d19be6dcc'
    nets=[]
    for root,h in [(s.LEARN,'f8dcc27546e9d4735c80868bc96424202e91f196be5de133461f6826571ad18e'),
                   (s.MODEL,'de9dd222c6900ab12bae84bbb0983f98a619e52aafd63f559ab4981633a67d88')]:
        assert digest(root/'network.pt')==h
        m=s.train.Network()
        m.load_state_dict(torch.load(root/'network.pt',map_location='cpu',weights_only=True))
        nets.append(m.eval())
    photos=torch.from_numpy(s.features())
    plans=[]
    for start in range(0,len(rows),12):
        if start%240==0:state('select',start)
        ib=slice(start,start+12)
        v,peers=batch(grid,pairs[ib],rows[ib],other[ib])
        x=s.train.lift(photos[pairs[ib,0]])
        p=s.correct(nets[0](x).sigmoid().numpy()*255,table).astype(float)/255
        q=nets[1](x).sigmoid().numpy().astype(float)
        candidates=np.stack([choices(a)[3:] for a in peers])
        compare=np.concatenate([v[:,[0,1,3]],candidates],axis=1)
        w=np.stack([agreement(f,compare) for f in (p,q)])
        assert np.isfinite(w).all()
        good=(w[:,:,2]-w[:,:,1]).min(axis=0)>.002
        gains=(w[:,:,3:]-w[:,:,:1]).min(axis=0)
        best=np.where(gains.max(1)>.002,1+gains.argmax(1),0)
        plans.extend(zip(good.tolist(),best.tolist()))
    assert len(plans)==7714
    pin(OUT/'blind.json',dict(protocol=digest(OUT/'protocol.json'),plans=plans))


def assess(pairs,rows,grid,other):
    sealed=read(OUT/'blind.json')
    assert digest(OUT/'protocol.json')==sealed['protocol']
    fixed,scaled=[],[]
    changed=np.zeros(len(NAMES),int)
    restored=0
    for start in range(0,len(rows),16):
        if start%480==0:state('compare',start)
        ib=slice(start,start+16)
        v,peers=batch(grid,pairs[ib],rows[ib],other[ib])
        approved,joint=[],[]
        for row,x,(accept,j) in zip(v,peers,sealed['plans'][ib],strict=True):
            approved.append(row[3] if accept else row[1])
            joint.append(choices(x)[j+2] if j else x[0])
            restored+=bool(np.any((row[4]>row[3]) & (row[3]==0)))
        w=np.concatenate([v,np.asarray(approved)[:,None],np.asarray(joint)[:,None]],axis=1)
        changed+=(w!=w[:,1:2]).any((2,3,4)).sum(0)
        t=grid[pairs[ib,0]].astype(float)/255
        fixed.extend(agreement(t,w))
        scaled.extend(np.hstack([aligned(t,w[:,i:i+3]) for i in (0,3,6)]))
    state('statistics',len(rows))
    metrics={}
    passed=True
    for label,v in [('fixed',np.asarray(fixed)),('aligned',np.asarray(scaled))]:
        assert v.shape==(7714,9) and np.isfinite(v).all()
        assert abs(v[:,2].mean()-read(E/'report.json')['metrics'][label]['always']['fill']['new'])<1.e-8
        assert abs(v[:,1].mean()-read(prev.OUT/'report.json')['metrics'][label]['over_original']['new'])<1.e-8
        main=summary(v[:,0],v[:,3])
        contrasts={NAMES[j]:summary(v[:,j],v[:,3]) for j in (1,2,4,5,6,7)}
        metrics[label]=dict(over_initial={name:summary(v[:,0],v[:,j]) for j,name in enumerate(NAMES) if j},
            protected_over=contrasts)
        passed &= main['delta']>=.010 and min(main['ci95'][0],*[contrasts[k]['ci95'][0] for k in ('cut','fill','shuffled')])>0
    pin(OUT/'report.json',dict(status='completed',n=len(rows),protocol=sealed['protocol'],blind=digest(OUT/'blind.json'),
        passed=bool(passed),metrics=metrics,vs_previous=dict(zip(NAMES,changed.tolist())),reopened=restored))


def run():
    state('verify')
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and digest(E/'report.json')==SOURCE and read(E/'report.json')['passed']
    assert digest(E/'protocol.json')==read(E/'report.json')['protocol']
    assert all(digest(Path(k+'.py'))==v for k,v in read(E/'protocol.json')['scripts'].items())
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    check()
    pairs,rows=registered()
    ids=swap(pairs)
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),parent=SOURCE,shuffled=ids.tolist(),
        scope='7714 training queries. Combine previous cut masks and additions supported by both peers. Apply cuts last. Total change <=30 percent. Require connectivity.',
        gate='Both proxy gains >=.010, paired lower95 positive against initial, cut, fill and shuffled support. Secondary only: majority, joint two-network agreement, fill if no cut.'))
    grid=np.load(NEW,mmap_mode='r',allow_pickle=False)
    if not (OUT/'blind.json').exists():choose(pairs,rows,grid,pairs[ids])
    assess(pairs,rows,grid,pairs[ids])


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(13)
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

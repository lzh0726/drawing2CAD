"""Train-bank diagnostic. Separate coordinate bias from material inference error."""
from pathlib import Path
import fcntl,os,time
import numpy as np
import torch
from bench_manifest import digest,publish,read
from iter2_joint import pin
from iter14_rank import inputs,rank,summary,augment,extra_features,volume,PAIRS,NFIT
import iter16_kernel as k
from iter32_grid import agreement
from iter32_lift import lift
from iter32_net import Network
from iter36_confirm import LEARN as F,NEW,OUT as D
from iter39_align import aligned

OUT=F.parent/'material_alignment'


def state(phase,n=0):
    publish(OUT/'state.json',dict(pid=os.getpid(),phase=phase,n=n,at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def folds(n):
    # Fit the ranker on three groups, set the mix on a fourth and evaluate on the fifth.
    group=np.random.default_rng(42).permutation(n)%5
    for j in range(5):
        test=group==j
        calib=group==(j+1)%5
        yield ~(test|calib),calib,test


def weight(kernel,score,y,cal):
    def center(x):return x-x.mean(axis=1,keepdims=True)
    d=center((score-kernel)[cal])
    err=center((y-kernel)[cal])
    return float(np.clip(np.sum(d*err)/max(1.e-12,np.sum(d*d)),0,1))


def rank_features(images,pairs,g,good):
    r=read(k.OUT/'report.json')
    coeff=read(k.OUT/'predictions.json')
    assert r['passed'] and r['predictions']==digest(k.OUT/'predictions.json')
    assert pairs[:,0].tolist()==coeff['queries']
    k.source()
    p=pairs[:NFIT][good]
    geo=g[:NFIT][good]
    v,a=rank.extract(images,p)
    x=rank.design(v,geo,a,'matched')
    indices=p[:,0]
    z=np.zeros(len(images))
    z[indices]=np.asarray(coeff['old'])[:NFIT][good]
    cues=extra_features(images,p,geo,z)
    train=augment(x,cues,'both')
    cues[:,:,-1]=volume.compare(np.repeat(np.asarray(coeff['new'])[:NFIT][good],3),geo.reshape(-1,7)).reshape(-1,3)
    return train,augment(x,cues,'both')


@torch.inference_mode()
def signals(images,pairs,grid,net):
    gathered=[]
    for i in range(0,len(pairs),12):
        if i%600==0:state('alignment',i)
        p=pairs[i:i+12]
        ref=grid[p[:,1:]]
        batch=torch.from_numpy(images[p[:,0]])
        real=grid[p[:,0]]
        mix=[]
        for q in (real,net(lift(batch)).sigmoid().numpy()*255,
                  net(lift(batch,permuted=True)).sigmoid().numpy()*255):
            raw=agreement(q,ref)
            adj=aligned(q,ref)
            assert adj.shape==raw.shape and np.isfinite(adj).all() and adj.min()>=0 and adj.max()<=1.00001
            mix.extend([raw,np.maximum(raw,adj)])
        gathered.append(np.stack(mix,axis=1))
    return dict(zip(('truth','truth_aligned','net','net_aligned','shuffle','shuffle_aligned'),
                    np.concatenate(gathered).transpose(1,0,2)))


def evaluate(train,x,y,signals,valid):
    n=len(y)
    take=lambda j:y[np.arange(n),j]
    primary={k:np.zeros(n,dtype=int) for k in ('kernel','truth','truth_aligned','net','net_aligned','shuffle_aligned')}
    weights=[]
    visits=np.zeros(n,dtype=int)
    for fit,cal,test in folds(n):
        state('crossfit',len(weights))
        assert (fit.astype(int)+cal+test==1).all()
        visits+=test
        model=rank.base.fit(train[fit],y[fit])
        base=rank.base.predict(x,model)
        assert np.isfinite(base).all()
        primary['kernel'][test]=base[test].argmax(1)
        w={k:weight(base,signals[k],y,cal&valid) for k in ('net','net_aligned')}
        weights.append(w)
        for m in primary:
            if m=='kernel':continue
            alpha=w['net_aligned' if m.endswith('_aligned') else 'net']
            pick=((1-alpha)*base+alpha*signals[m]).argmax(1)
            primary[m][test]=np.where(valid,pick,base.argmax(1))[test]
    assert (visits==1).all()
    # Give the known query grid the exact same mix as the prediction.
    base=take(primary['kernel'])
    raw={m:take(np.where(valid,s.argmax(1),primary['kernel'])) for m,s in signals.items()}
    mix={m:take(j) for m,j in primary.items()}
    def stats(mapping):
        out={k:summary(base,v) for k,v in mapping.items() if k!='kernel'}
        for name in ('net','truth'):
            out[name+'_alignment_effect']=summary(mapping[name],mapping[name+'_aligned'])
        out['truth_in_place_of_net']=summary(mapping['net_aligned'],mapping['truth_aligned'])
        return out
    m=stats(mix)
    r=m['net_aligned']
    d=m['net_alignment_effect']
    passed=r['delta']>=.005 and r['ci95'][0]>0 and d['delta']>=.002 and d['ci95'][0]>0 and r['new']>m['shuffle_aligned']['new']
    return dict(raw=stats(raw),mix=m,weights=weights,passed=bool(passed),n=n,complete=int(valid.sum()))


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    state('preflight')
    screen=read(D/'report.json')
    protocol=read(F/'protocol.json')
    assert screen['passed'] and digest(NEW)==screen['grid']['grid']
    assert digest(F/'protocol.json')=='c47949a618b27e67639aa8eed152d3705c4fd3b588952d4c66bb92ac697cb293'
    assert protocol['base']==digest(k.OUT/'report.json') and protocol['pairs']==digest(PAIRS/'report.json')
    assert all(digest(Path(n))==v for n,v in protocol['files'].items())
    pin(OUT/'protocol.json',dict(scope='Only the 7985 training ranking triples. No held, dev or test scores.',
        script=digest(Path(__file__)),align=digest(Path('iter39_align.py')),screen=digest(D/'report.json'),
        source=digest(F/'protocol.json'),split=digest(F/'split.json'),seed=42,
        design='3 folds rank fit, 1 for blending, 1 evaluation. Max over fixed and centered inertia scale. Known query and shuffled with identical blend. Incomplete keeps kernel for every arm.',
        gate='Aligned mix over kernel >=.005 and over direct mix >=.002, both lower95 positive, above shuffled. No release.'))
    state('features')
    _,images,pairs,_,_,g,good,y=inputs()
    p=pairs[:NFIT][good]
    assert len(p)==7985
    split=read(F/'split.json')
    assert not np.isin(pairs[:,0],split['train']+split['check']).any()
    grid=np.load(NEW,mmap_mode='r',allow_pickle=False)
    present=grid.reshape(len(grid),-1).any(1)
    assert not present[pairs[NFIT:,0]].any()
    valid=present[p].all(1)
    assert valid.sum()==screen['measured']==7714
    train,x=rank_features(images,pairs,g,good)
    state('await_weights')
    if not (F/'fit.json').is_file():
        with (F/'lock').open('r') as file:fcntl.flock(file,fcntl.LOCK_SH)
    fitted=read(F/'fit.json')
    assert fitted['weights']==digest(F/'network.pt') and fitted['protocol']==digest(F/'protocol.json')
    assert fitted['split']==digest(F/'split.json')
    net=Network()
    net.load_state_dict(torch.load(F/'network.pt',weights_only=True,map_location='cpu'))
    net.eval()
    scores=signals(images,p,grid,net)
    f=OUT/'signals.npz'
    if not f.exists():
        tmp=f.with_suffix('.pending')
        with tmp.open('wb') as handle:np.savez(handle,**scores,queries=p[:,0],valid=valid)
        tmp.replace(f)
    with np.load(f,allow_pickle=False) as h:
        assert np.array_equal(p[:,0],h['queries']) and all(np.array_equal(a,h[m]) for m,a in scores.items())
    result=evaluate(train,x,y[good],scores,valid)
    pin(OUT/'report.json',dict(status='completed',protocol=digest(OUT/'protocol.json'),
        signals=digest(f),fit=digest(F/'fit.json'),**result))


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
                state('completed',7985)
            except Exception:
                state('attention_required')
                raise

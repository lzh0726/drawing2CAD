"""Four independent Fine fits with a fixed optimizer budget and two paired seeds."""
from no_retrieval_ordered import configure,Ordered,verify,Fine
import os,sys,subprocess,fcntl,time,hashlib
from pathlib import Path
import torch
from torch import nn
import numpy as np
from safetensors.torch import load_file,save_file
from no_retrieval_scale_data import OUT,ROOT,STORE,CACHE
from no_retrieval_fit64 import field,cameras,rotate,W
from no_retrieval_detail_train import status,free
from bench_manifest import digest,read
from iter2_joint import pin
from iter44_loss import partial

STEPS=7700
B=24
SEEDS=(42,731)
MODES={f'{k}_{s}':[k,s] for s in SEEDS for k in ['original','expanded']}


def protocol():
    r=read(OUT/'dataset.json')
    source=read(OUT/'data_protocol.json')
    assert r['protocol']==digest(OUT/'data_protocol.json') and source['old']==digest(ROOT/'dataset.json')
    assert all(digest(Path(k))==v for k,v in source['scripts'].items())
    assert r['indices']==digest(OUT/'indices.json') and (r['original'],r['expanded'],r['check'])==(9008,16923,382)
    assert not r['overlap_ids'] and not r['overlap_with_check_by_shape']
    return dict(dataset=digest(OUT/'dataset.json'),original=r['original'],expanded=r['expanded'],check=r['check'],
        source_weights=digest(W),seeds=list(SEEDS),arms=MODES,steps=STEPS,batch=B,lr=.002,
        code={k:digest(Path(k)) for k in [Path(__file__).name,'no_retrieval_ordered.py','no_retrieval_fit64.py','iter44_loss.py','camera_symmetry.py']},
        method='Train from scratch, same weights and camera augmentation schedule within each seed. Equal updates, 24 samples per full batch. Shuffle complete passes, carry tails over. Original+new samples only in larger arm.',
        primary='Paired comparison of mean soft score across two seeds per case. Both seeds positive, mean improvement >= .005, paired CI lower > 0, no increase in mean count of over/underfilled cases. No promotion without CAD validation.',
        secondary='Mean of predictions before scoring vs same two-way ensemble, older 9223 model as descriptive baseline. Keep all 382. No reuse of a test-specific program or lookup.')


def data(group):
    meta=read(OUT/'dataset.json')
    ids=read(OUT/'indices.json')
    assert len(set(ids['original']))==meta['original'] and len(set(ids['extra_pool_indices']))==meta['extra']
    assert not set(ids['original'])&set(ids['check'])
    assert ids['check']==read(ROOT/'indices.json')['check']
    sel=ids['check' if group=='check' else 'original']
    def get(k):
        f=CACHE/(k+'.npy')
        assert digest(f)==read(ROOT/'dataset.json')['hashes'][k]
        a=np.load(f,allow_pickle=False,mmap_mode='r')[sel]
        if group=='expanded':
            g=STORE/(k+'.npy')
            assert digest(g)==meta['hashes'][k]
            a=np.concatenate((a,np.load(g,mmap_mode='r',allow_pickle=False)))
        assert len(a)==meta[group] and a.dtype==np.uint8
        return torch.from_numpy(a).cuda()
    return get('images'),get('fields')


def batches(n,seed,steps):
    rg=np.random.default_rng(seed)
    tail=np.empty(0,dtype=np.int64)
    while steps:
        stream=np.r_[tail,rg.permutation(n)]
        k=min(steps,len(stream)//B)
        for batch in stream[:k*B].reshape(k,B):yield batch
        tail=stream[k*B:]
        steps-=k


def fit(mode):
    group,seed=MODES[mode]
    folder=OUT/mode
    folder.mkdir(exist_ok=True)
    status(folder,'loading')
    x,t=data(group)
    torch.manual_seed(seed)
    model=Ordered().cuda()
    for m in model.modules():
        if isinstance(m,nn.Conv3d):m.to(memory_format=torch.channels_last_3d)
    initial=hashlib.sha256(b''.join(z.detach().cpu().numpy().tobytes() for z in model.parameters())).hexdigest()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.005)
    cycle=torch.optim.lr_scheduler.OneCycleLR(opt,.002,total_steps=STEPS,pct_start=.08)
    aug=np.random.default_rng(10000+seed).integers(16,size=STEPS)
    visits=np.zeros(len(t),np.int32)
    start=time.time()
    torch.cuda.reset_peak_memory_stats()
    window=[]
    loss_curve=[]
    model.train()
    for step,idx in enumerate(batches(len(t),seed,STEPS),1):
        assert len(idx)==B
        np.add.at(visits,idx,1)
        k=int(aug[step-1])
        j=torch.as_tensor(idx,device='cuda')
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):z=model(cameras(x[j],k))
        loss=partial(z.float(),rotate(t[j],k).float()/255.)
        if not torch.isfinite(loss):raise ArithmeticError('loss')
        loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        cycle.step()
        window.append(float(loss.detach()))
        if step in [1,5] or not step%100:
            peak=torch.cuda.max_memory_allocated()/2**30
            assert peak<26.4
            status(folder,'fit',step=step,steps=STEPS,loss=float(np.mean(window)),grad=float(gn),
                   elapsed=time.time()-start,peak_gib=peak)
            if not step%100:
                loss_curve.append(float(np.mean(window)))
                window=[]
    assert cycle.last_epoch==STEPS and visits.max()-visits.min()<=1 and visits.min()>0 and visits.sum()==B*STEPS
    path=folder/'field.safetensors'
    tmp=path.with_suffix('.part')
    assert not path.exists() and not tmp.exists()
    save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(tmp))
    tmp.replace(path)
    pin(folder/'fit.json',dict(protocol=digest(OUT/'protocol.json'),group=group,seed=seed,
        weights=digest(path),initial=initial,augment=hashlib.sha256(aug).hexdigest(),steps=STEPS,n=len(t),
        coverage=[int(visits.min()),int(visits.max())],samples=B*STEPS,peak_gib=peak,seconds=time.time()-start,loss_curve=loss_curve))
    status(folder,'sealed',steps=step)


def signed():
    rows={}
    for k,(g,s) in MODES.items():
        rec=read(OUT/k/'fit.json')
        assert rec['protocol']==digest(OUT/'protocol.json') and rec['group']==g and rec['seed']==s
        assert rec['steps']==STEPS and rec['weights']==digest(OUT/k/'field.safetensors')
        rows[k]=rec
    for seed in SEEDS:
        for key in ['initial','augment','samples']:
            assert len({r[key] for r in rows.values() if r['seed']==seed})==1
    return dict(protocol=digest(OUT/'protocol.json'),weights={k:r['weights'] for k,r in rows.items()})


def summarize(pairs):
    soft={k:np.array(d['soft']) for k,d in pairs.items()}
    ratios={k:np.array(d['ratio']) for k,d in pairs.items()}
    assert all(len(v)==382 for v in soft.values())
    assert abs(soft['historical'].mean()-read(ROOT/'summary.json')['new'])<.0002
    boot=np.random.default_rng(42).integers(382,size=(10000,382))
    def compare(u,v):
        d=u-v
        return dict(delta=float(d.mean()),ci95=np.quantile(d[boot].mean(1),[.025,.975]).tolist(),
            wins=int((d>1e-6).sum()),losses=int((d< -1e-6).sum()),high_hurt=int(((v>=.78)&(d<-.08)).sum()))
    low=soft['historical']<.5
    over=ratios['historical']>1.5
    assert low.sum()==36 and over.sum()==33
    tab={k:dict(soft=float(v.mean()),excess=int((ratios[k]>1.5).sum()),short=int((ratios[k]<2/3).sum()),
                on_prior_low=float(v[low].mean()),on_prior_over=float(v[over].mean()),
                vs_prior=compare(v,soft['historical'])) for k,v in soft.items()}
    def mean(g):return np.mean([soft[g+'_'+str(s)] for s in SEEDS],axis=0)
    def errors(g):return sum(tab[f'{g}_{s}']['excess']+tab[f'{g}_{s}']['short'] for s in SEEDS)
    main=compare(mean('expanded'),mean('original'))
    each={str(s):compare(soft[f'expanded_{s}'],soft[f'original_{s}']) for s in SEEDS}
    ok=main['delta']>=.005 and main['ci95'][0]>0 and all(v['delta']>0 for v in each.values()) and errors('expanded')<=errors('original')
    return dict(primary_pass=ok,primary=main,per_seed=each,arms=tab,
        ensemble=compare(soft['expanded'],soft['original']),n=382,scoring='auxiliary soft overlap only')


@torch.inference_mode()
def evaluate():
    assert read(OUT/'sealed.json')==signed()
    x,y=data('check')
    t=y.cpu().float()/255.
    rec={}
    def metrics(k,p):
        assert p.shape==t.shape and torch.isfinite(p).all()
        soft=torch.minimum(t,p).sum((1,2,3))/torch.maximum(t,p).sum((1,2,3))
        ratio=p.sum((1,2,3))/t.sum((1,2,3))
        rec[k]=dict(soft=soft.tolist(),ratio=ratio.tolist())
    net=Fine().eval().cuda()
    net.load_state_dict(load_file(str(W)))
    metrics('historical',field(net,x,'cuda'))
    for g in ('original','expanded'):
        vs=[]
        for s in SEEDS:
            k=f'{g}_{s}'
            status(OUT,'evaluate',mode=k)
            net.load_state_dict(load_file(str(OUT/k/'field.safetensors')))
            vs.append(field(net,x,'cuda'))
            metrics(k,vs[-1])
        metrics(g,(vs[0]+vs[1])*.5)
    pin(OUT/'pairs.json',rec)
    pin(OUT/'summary.json',dict(**summarize(rec),seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'pairs.json')))
    status(OUT,'complete')


def launch():
    pin(OUT/'protocol.json',protocol())
    while True:
        todo=[k for k in MODES if not (OUT/k/'fit.json').exists()]
        if not todo:pin(OUT/'sealed.json',signed())
        for _ in range(6):
            gpus=free()
            if gpus:break
            time.sleep(2)
        if not gpus:
            status(OUT,'no_idle_gpu',pending=todo or ['evaluate'])
            return
        jobs={}
        for k,i in zip(todo or ['evaluate'],gpus):
            with (OUT/f'{k}_{os.getpid()}.log').open('xb') as fd:
                jobs[k]=(i,subprocess.Popen([sys.executable,'-Bu',__file__,k],env=dict(os.environ,CUDA_VISIBLE_DEVICES=i),
                    stdout=fd,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL))
        status(OUT,'training' if todo else 'validation',workers={k:[i,p.pid] for k,(i,p) in jobs.items()})
        codes={k:p.wait() for k,(_,p) in jobs.items()}
        if any(codes.values()):
            status(OUT,'attention_required',codes=codes)
            return
        if not todo:return


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    if sys.argv[1:]==['check']:
        print('CPU projection error',verify())
        protocol()
        for n in [9008,16923]:
            j=np.concatenate(list(batches(n,42,STEPS)))
            assert len(j)==B*STEPS and np.ptp(np.bincount(j))<=1 and len(np.unique(j))==n
        print('Data, code pins, batch streams OK')
    elif sys.argv[1:]:
        mode,=sys.argv[1:]
        assert mode in (*MODES,'evaluate') and read(OUT/'protocol.json')==protocol()
        configure()
        if mode=='evaluate':evaluate()
        else:fit(mode)
    else:
        assert not os.environ.get('CUDA_VISIBLE_DEVICES')
        with (OUT/'fit.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (OUT/'summary.json').exists():launch()

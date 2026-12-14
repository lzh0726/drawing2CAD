"""Train small image-alignment corrections with the previous 64^3 network held constant."""
import os,fcntl,time,sys,subprocess
from pathlib import Path
import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file,save_file
from bench_manifest import read,digest,publish
from iter2_joint import pin
from no_retrieval_detail_data import OUT,X,ROOT,CACHE
from no_retrieval_detail_net import ARMS,Refine,predict
from no_retrieval_fit64 import Fine, W, inputs, cameras, rotate, field
from iter44_loss import partial

SEED=20261215
MICRO=6
BATCH=24
EPOCHS=8
LR=.0015


def protocol():
    data=read(OUT/'images.json')
    assert data['n']==9605 and data['train_check_encoded_duplicates']==0
    assert data['protocol']==digest(OUT/'image_protocol.json')
    src=read(OUT/'image_protocol.json')
    assert src['prior']==digest(ROOT/'dataset.json') and src['script']==digest(Path('no_retrieval_detail_data.py'))
    assert read(ROOT/'summary.json')['weights']==digest(W)
    return dict(source=digest(OUT/'images.json'),scripts={k:digest(Path(k)) for k in
        ['no_retrieval_detail_data.py','no_retrieval_detail_net.py','no_retrieval_detail_train.py',
         'no_retrieval_fit64.py','iter44_loss.py','iter32_lift.py']},teacher=digest(W),
        modes=list(ARMS),train=9223,check=382,batch=BATCH,micro=MICRO,seed=SEED,epochs=EPOCHS,lr=LR,
        invariant='Prior in eval mode with no parameter or statistic update. Same initial residual head, labels, optimizer schedule, examples and order. Train with IoU/Dice only.',
        design='shape: field only. coarse: 64px at 32^3 centers. aligned: 64px at 64^3 centers. detail: 128px at those same 64^3 centers. Four yaws on evaluation.',
        main='detail vs aligned mean soft overlap >= +.003, paired lower CI95>0, and detail vs unchanged >=+.005. No increase in combined excess or shortage vs unchanged. Fewer than 3 prior-good cases dropping by .08+. No change to sealed evaluation jobs.',
        secondary='Test exact sample positions vs 32-grid broadcast and bound where evidence helps. No inference labels or CAD lookup.')


def status(base,phase,**info):
    publish(base/'state.json',dict(phase=phase,pid=os.getpid(),time=time.time(),**info))


def load_views():
    assert digest(X)==read(OUT/'images.json')['views']
    return torch.from_numpy(np.load(X,allow_pickle=False)).cuda()


def train(name,prior,x,hi,truth,ids):
    start=time.time()
    folder=OUT/name
    folder.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    head=Refine(name).cuda()
    for m in head.modules():
        if isinstance(m,nn.Conv3d):m.to(memory_format=torch.channels_last_3d)
    opt=torch.optim.AdamW(head.parameters(),lr=LR,weight_decay=.005)
    steps=EPOCHS*((len(ids)+BATCH-1)//BATCH)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,LR,steps,pct_start=.1)
    history=[]
    torch.cuda.reset_peak_memory_stats()
    for ep in range(EPOCHS):
        order=rng.permutation(ids)
        total=0.
        for j in range(0,len(ids),BATCH):
            ix=torch.as_tensor(order[j:j+BATCH],device='cuda')
            aug=int(rng.integers(16))
            opt.zero_grad(set_to_none=True)
            for q in ix.split(MICRO):
                low=cameras(x[q],aug)
                view=cameras(hi[q],aug) if name=='detail' else low
                y=rotate(truth[q],aug).float()/255
                with torch.no_grad():z=prior(low)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    output=head(z,view)
                cost=partial(output.float(),y)
                if not torch.isfinite(cost):raise ValueError('loss')
                (cost*(len(q)/len(ix))).backward()
                total+=float(cost.detach())*len(q)
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sch.step()
            if sch.last_epoch in (1,5) or sch.last_epoch%50==0:
                peak=torch.cuda.max_memory_allocated()/2**30
                assert peak<23.9
                status(folder,'fit',epoch=ep+1,step=sch.last_epoch,steps=steps,elapsed=time.time()-start,
                    mean_loss=total/(j+len(ix)),peak_gib=peak)
        history.append(total/len(ids))
    assert steps==sch.last_epoch==3080 and not prior.training
    origin=load_file(str(W))
    assert all(torch.equal(t.cpu(),origin[k]) for k,t in prior.state_dict().items())
    target=folder/'residual.safetensors'
    tmp=target.with_suffix('.pending')
    assert not target.exists() and not tmp.exists()
    save_file({k:v.cpu().contiguous() for k,v in head.state_dict().items()},str(tmp))
    tmp.replace(target)
    pin(folder/'fit.json',dict(mode=name,protocol=digest(OUT/'protocol.json'),frozen=True,
        model=digest(target),steps=steps,elapsed=time.time()-start,loss=history,
        parameters=sum(m.numel() for m in head.parameters()),peak_gib=torch.cuda.max_memory_allocated()/2**30))
    status(folder,'sealed',steps=steps)


def evaluate(prior,x,hi,truth,ids):
    sig=read(OUT/'sealed.json')
    assert sig['protocol']==digest(OUT/'protocol.json') and set(sig['models'])==set(ARMS)
    images,detail=x[ids],hi[ids]
    t=truth[ids].cpu().float()/255.
    stats={}
    for key in ['initial',*ARMS]:
        status(OUT,'check',mode=key)
        if key=='initial':p=field(prior,images,'cuda')
        else:
            path=OUT/key/'residual.safetensors'
            assert digest(path)==sig['models'][key]
            net=Refine(key).eval()
            net.load_state_dict(load_file(str(path)))
            p=predict(prior,net.cuda(),images,detail,'cuda')
        assert torch.isfinite(p).all() and p.shape==t.shape
        ov=torch.minimum(p,t).sum((1,2,3))/torch.maximum(p,t).sum((1,2,3))
        ratio=p.sum((1,2,3))/t.sum((1,2,3))
        stats[key]=dict(soft=ov.double().numpy(),mass=ratio.double().numpy())
    pin(OUT/'pairs.json',{k:{n:v.tolist() for n,v in r.items()} for k,r in stats.items()})
    orig=stats['initial']['soft']
    assert abs(float(orig.mean())-read(ROOT/'summary.json')['new'])<.0002
    idx=np.random.default_rng(42).integers(len(ids),size=(10000,len(ids)))
    def cmp(k,ref):
        b=stats[ref]['soft']
        diff=stats[k]['soft']-b
        return dict(delta=float(diff.mean()),ci=np.quantile(diff[idx].mean(1),[.025,.975]).tolist(),
            wins=int((diff>1e-6).sum()),losses=int((diff< -1e-6).sum()),hurt=int(((b>=.78)&(diff<-.08)).sum()))
    tab={}
    for k,r in stats.items():
        m=r['mass']
        tab[k]=dict(soft=float(r['soft'].mean()),over=int((m>1.5).sum()),under=int((m<2/3).sum()),
            prior_dense=float(r['soft'][stats['initial']['mass']>1.5].mean()),worst38=float(np.sort(r['soft'])[:38].mean()),
            vs_original=cmp(k,'initial'))
    a,b=tab['detail'],tab['initial']
    d=cmp('detail','aligned')
    ok=d['delta']>=.003 and d['ci'][0]>0 and a['vs_original']['delta']>=.005 and a['vs_original']['hurt']<3 and a['over']+a['under']<=b['over']+b['under']
    pin(OUT/'summary.json',dict(arms=tab,n=len(ids),primary_pass=ok,vs_aligned=d,vs_coarse=cmp('aligned','coarse'),
        vs_shape=cmp('coarse','shape'),seal=digest(OUT/'sealed.json'),cases=digest(OUT/'pairs.json')))
    status(OUT,'complete')

def run(mode):
    assert protocol()==read(OUT/'protocol.json')
    assert torch.cuda.device_count()==1 and 'A6000' in torch.cuda.get_device_name(0)
    assert torch.cuda.mem_get_info()[0]>40*2**30
    torch.cuda.set_per_process_memory_fraction(.50)
    torch.set_num_threads(2)
    prior=Fine().eval()
    prior.load_state_dict(load_file(str(W)))
    prior=prior.cuda().requires_grad_(False)
    x,y,idx=inputs()
    hi=load_views() if mode in ('check','detail') else None
    if mode=='check':evaluate(prior,x,hi,y,idx['check'])
    else:train(mode,prior,x,hi,y,idx['train'])


def free():
    def query(q):return subprocess.check_output(['nvidia-smi',q,'--format=csv,noheader,nounits']).decode().splitlines()
    occupied=query('--query-compute-apps=gpu_uuid')
    gpu=[r.split(',') for r in query('--query-gpu=index,name,memory.free,utilization.gpu,uuid')]
    assert len(gpu)==4 and all('A6000' in g[1] for g in gpu)
    return [i for i,_,m,u,uid in gpu if int(m)>46500 and int(u)<15 and uid.strip() not in occupied]


def launch(mode,i):
    env=os.environ.copy()
    env['CUDA_VISIBLE_DEVICES']=i
    log=OUT/(mode+'_'+str(os.getpid())+'.log')
    with log.open('xb') as f:
        return subprocess.Popen([sys.executable,'-Bu',str(Path(__file__)),mode],env=env,
            stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)


def driver():
    pin(OUT/'protocol.json',protocol())
    left=[k for k in ARMS if not (OUT/k/'fit.json').exists()]
    while left:
        jobs={k:(i,launch(k,i)) for k,i in zip(left,free())}
        if not jobs:
            status(OUT,'no_idle_gpu',pending=left)
            return
        status(OUT,'training',workers={k:[i,p.pid] for k,(i,p) in jobs.items()})
        s={k:p.wait() for k,(_,p) in jobs.items()}
        if any(s.values()):
            status(OUT,'attention_required',codes=s)
            return
        left=[k for k in left if k not in jobs]
    signed={}
    for k in ARMS:
        f=read(OUT/k/'fit.json')
        assert f['protocol']==digest(OUT/'protocol.json') and f['mode']==k and f['steps']==3080 and f['frozen']
        assert digest(OUT/k/'residual.safetensors')==f['model']
        signed[k]=f['model']
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),models=signed))
    for _ in range(8):
        gpu=free()
        if gpu:break
        time.sleep(2)
    if not gpu:
        status(OUT,'no_idle_gpu',pending=['check'])
        return
    p=launch('check',gpu[0])
    status(OUT,'validation',job=p.pid,gpu=gpu[0])
    if p.wait()!=0:status(OUT,'attention_required',stage='validation')


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    if sys.argv[1:]:
        mode,=sys.argv[1:]
        assert mode in (*ARMS,'check')
        run(mode)
    else:
        assert not os.environ.get('CUDA_VISIBLE_DEVICES')
        with (OUT/'driver.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (OUT/'summary.json').exists():driver()

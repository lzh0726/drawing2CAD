"""A fixed-budget ablation of thickness supervision and online hard-case reweighting.
No CAD programs, retrieval, evaluation geometry or per-instance labels as model inputs.
"""
import fcntl
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from bench_manifest import RUN,read,digest,publish
from iter2_joint import pin
from no_retrieval_fit64 import Fine,inputs,cameras,rotate,field,ROOT,W,BATCH
from iter44_loss import partial

OUT=RUN/'no_retrieval/material64_replay_v1'
STEPS=8
SEED=20261215
MODES=('continued','thickness','adaptive')
LR=.00035


def report(phase,**kw):
    publish(OUT/'progress.json',dict(pid=os.getpid(),time=time.time(),phase=phase,**kw))


def objective(z,y,mode):
    if mode=='continued':return partial(z,y)
    p=z.sigmoid()
    a,b=p.flatten(1),y.flatten(1)
    va,vb=a.sum(1),b.sum(1)
    ratio=torch.log((va+1.)/(vb+1.))
    cost=F.smooth_l1_loss(ratio,torch.zeros_like(ratio),reduction='none',beta=.20)
    # Project column thickness on each of the three model axes, not just silhouette.
    diff=sum((p.sum(k)-y.sum(k)).abs().sum((1,2)) for k in (1,2,3))
    rays=diff/(3*(va+vb+1.))
    overlap=torch.minimum(a,b).sum(1)/torch.maximum(a,b).sum(1).clamp_min(1.e-7)
    dice=(2*(a*b).sum(1)+1)/((a.square()+b.square()).sum(1)+1)
    penalty=2.-dice-overlap+.30*cost+.60*rays
    if mode=='thickness':return penalty.mean()
    assert mode=='adaptive'
    # Same training examples/optimizer budget. Stop gradients on the priority signal.
    scale=1+1.5*(ratio.detach().abs()/.5).clamp(max=1)+.5*(1-overlap.detach())
    return (penalty*scale).sum()/scale.sum()


def unit():
    torch.set_num_threads(3)
    t=torch.zeros(3,8,8,8)
    t[:,2:6,2:6,1:7]=1.
    t[:,3:5,3:5,1:7]=0.
    t[1]*=.40
    full=t.clone()
    full[:,:,3:5,1:7]=1.
    for mode in MODES:
        correct=objective(torch.logit(t.clamp(.001,.999)),t,mode)
        error=objective(torch.logit(full.clamp(.001,.999)),t,mode)
        z=torch.zeros_like(t,requires_grad=True)
        loss=objective(z,t,mode)
        loss.backward()
        assert correct<error and torch.isfinite(z.grad).all()
        assert z.grad[0,2,2,2]<0 and z.grad[0,3,3,3]>0
    assert len(MODES)==3
    # Test forward, backward and optimizer state with the actual architecture.
    torch.manual_seed(SEED)
    model=Fine()
    opt=torch.optim.AdamW(model.parameters(),lr=LR)
    x=torch.randint(256,(2,3,8,64,64),dtype=torch.uint8)
    y=torch.zeros(2,64,64,64)
    y[:,10:40,10:40,10:40]=1.
    for mode in MODES:
        opt.zero_grad(set_to_none=True)
        z=model(x)
        loss=objective(z,y,mode)
        assert z.shape==y.shape and torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    print('loss, direction, architecture and optimizer OK')


def protocol():
    data=read(ROOT/'dataset.json')
    assert (data['train'],data['check'])==(9223,382)
    assert read(ROOT/'summary.json')['passed'] and digest(W)==read(ROOT/'summary.json')['weights']
    prior=read(ROOT/'protocol.json')
    assert digest(ROOT/'protocol.json')==read(ROOT/'summary.json')['protocol']
    assert all(digest(Path(f))==h for f,h in prior['scripts'].items())
    return dict(dataset=digest(ROOT/'dataset.json'),original=digest(W),script=digest(Path(__file__)),
        train=data['train'],check=data['check'],modes=list(MODES),epochs=STEPS,batch=BATCH,max_lr=LR,
        seed=SEED,loss='control=original, thickness adds symmetric log mass and 3 axial thickness losses, adaptive also weights detached log mass error and low overlap per mini-batch',
        design='same initialization, examples, camera order and optimizer budget. All checkpoints locked before looking at 382 check items.',
        primary='adaptive vs continued: mean soft overlap gain >=.003, paired lower CI95>0, fewer >1.5x mass excesses and no extra <2/3x shortages. Also compare both to unchanged prior.',
        interpretation='auxiliary field validation only. Changes to CAD must pass separate OCCT assessment. Frozen fresh128 untouched.')


def train(x,y,ids,mode,h):
    torch.manual_seed(SEED)
    rg=np.random.default_rng(SEED)
    folder=OUT/mode
    folder.mkdir(exist_ok=True)
    target=folder/'field.safetensors'
    if (folder/'fit.json').exists():
        old=read(folder/'fit.json')
        assert old['protocol']==h and old['weights']==digest(target)
        return
    assert not target.exists()
    net=Fine()
    net.load_state_dict(load_file(str(W)),strict=True)
    net=net.cuda().train()
    for m in net.modules():
        if isinstance(m,nn.Conv3d):m.to(memory_format=torch.channels_last_3d)
    opt=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.005)
    total=STEPS*((len(ids)+BATCH-1)//BATCH)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,LR,total,pct_start=.1)
    start=time.time()
    torch.cuda.reset_peak_memory_stats()
    means=[]
    for epoch in range(STEPS):
        order=rg.permutation(ids)
        loss_sum=0.
        for off in range(0,len(ids),BATCH):
            idx=torch.as_tensor(order[off:off+BATCH],device='cuda')
            k=int(rg.integers(16))
            eye=cameras(x[idx],k)
            true=rotate(y[idx],k).float()/255.
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                z=net(eye)
            loss=objective(z.float(),true,mode)
            if not torch.isfinite(loss):raise ArithmeticError('nonfinite')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            loss_sum+=float(loss.detach())*len(idx)
            if sched.last_epoch in (1,5) or sched.last_epoch%50==0:
                report('fit',mode=mode,step=sched.last_epoch,total=total,epoch=epoch+1,mean_loss=loss_sum/(off+len(idx)),
                     seconds=time.time()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30)
        means.append(loss_sum/len(ids))
    assert sched.last_epoch==total
    pending=target.with_suffix('.pending')
    save_file({k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()},str(pending))
    pending.replace(target)
    pin(folder/'fit.json',dict(mode=mode,steps=total,elapsed=time.time()-start,weights=digest(target),protocol=h,
         peak_gib=torch.cuda.max_memory_allocated()/2**30,loss=means))

def evaluate(x,y,check,h):
    report('auxiliary_check')
    files={'original':W,**{k:OUT/k/'field.safetensors' for k in MODES}}
    for k in MODES:
        f=read(OUT/k/'fit.json')
        assert digest(files[k])==f['weights'] and f['protocol']==h
    pin(OUT/'sealed.json',dict(protocol=h,trained={k:digest(p) for k,p in files.items()}))
    vt=y[check].float().cpu()/255.
    images=x[check]
    raw={}
    model=Fine().cuda().eval()
    for k,p in files.items():
        model.load_state_dict(load_file(str(p)),strict=True)
        with torch.inference_mode():pred=field(model,images,'cuda')
        hit=torch.minimum(pred,vt).sum((1,2,3))
        counts=torch.maximum(pred,vt).sum((1,2,3))
        ratios=pred.sum((1,2,3))/vt.sum((1,2,3))
        assert torch.isfinite(ratios).all() and torch.all(counts>0)
        raw[k]=dict(soft=(hit/counts).double().numpy(),mass=ratios.double().numpy())
    pin(OUT/'paired.json',{k:{a:b.tolist() for a,b in q.items()} for k,q in raw.items()})
    assert abs(float(raw['original']['soft'].mean())-read(ROOT/'summary.json')['new'])<.0002
    idx=np.random.default_rng(42).integers(len(check),size=(10000,len(check)))
    low=raw['original']['mass']>1.5
    def compare(a,b):
        d=raw[a]['soft']-raw[b]['soft']
        return dict(delta=float(d.mean()),ci95=np.quantile(d[idx].mean(1),[.025,.975]).tolist(),
            wins=int((d>1.e-6).sum()),losses=int((d< -1.e-6).sum()),
            high_hurt=int(((raw[b]['soft']>=.78)&(d<-.08)).sum()))
    table={}
    for k,r in raw.items():
        m=r['mass']
        table[k]=dict(soft=float(r['soft'].mean()),excess=int((m>1.5).sum()),short=int((m<2/3).sum()),
            mean_abs_log_mass=float(np.abs(np.log(m.clip(1.e-8))).mean()),overfill_subset=float(r['soft'][low].mean()) if low.any() else None,
            vs_extended=compare(k,'continued'),vs_initial=compare(k,'original'))
    a,b=table['adaptive'],table['continued']
    d=a['vs_extended']
    passed=d['delta']>=.003 and d['ci95'][0]>0 and a['excess']<b['excess'] and a['short']<=b['short']
    pin(OUT/'summary.json',dict(n=len(check),arms=table,primary_pass=passed,seal=digest(OUT/'sealed.json'),
           metric='soft volumetric overlap, auxiliary 382 only',scores=digest(OUT/'paired.json')))
    report('complete',n=len(check))


def main():
    plan=read(OUT/'protocol.json')
    assert plan==protocol() and torch.cuda.device_count()==1 and 'A6000' in torch.cuda.get_device_name(0)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.50)
    assert torch.cuda.mem_get_info()[0]>40*2**30
    h=digest(OUT/'protocol.json')
    x,y,idx=inputs()
    assert max(idx['train'])<9256<=min(idx['check'])
    for mode in MODES:train(x,y,idx['train'],mode,h)
    evaluate(x,y,idx['check'],h)


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    if sys.argv[1:]==['check']:
        unit()
        print(protocol()['train'])
    elif sys.argv[1:]==['freeze']:
        unit()
        pin(OUT/'protocol.json',protocol())
    else:
        assert len(sys.argv)==1 and (OUT/'protocol.json').is_file()
        with (OUT/'trainer.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:main()
            except Exception as err:
                report('attention_required',error=type(err).__name__)
                raise

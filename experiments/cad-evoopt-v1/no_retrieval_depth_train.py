"""Frozen three-arm ablation. Training never calls the CAD scorer."""
import fcntl
from pathlib import Path
import os,sys,time
import numpy as np
import torch
from torch import nn
from safetensors.torch import save_file,load_file
from iter2_joint import pin
from bench_manifest import RUN,digest,read,publish
from no_retrieval_depth_data import OUT as DATA,DEPTH
from no_retrieval_depth_net import DepthNet,MODES,objective,smoke
from no_retrieval_fit64 import field,cameras,rotate,W,ROOT,BATCH,inputs,Fine
import no_retrieval_replay as base

OUT=RUN/'no_retrieval/material64_depth_v1'
SEED=base.SEED
EPOCHS=base.STEPS
WIDE=.002
RATE=base.LR


def protocol():
    ref=base.protocol()
    assert ref==read(base.OUT/'protocol.json') and ref['train']==9223 and ref['check']==382
    assert digest(Path('no_retrieval_depth_data.py'))==read(DATA/'protocol.json')['code']
    return dict(source=digest(ROOT/'dataset.json'),train=9223,check=382,steps=3080,batch=BATCH,seed=SEED,
        prior=digest(W),epochs=EPOCHS,rate=RATE,head_rate=WIDE,modes=list(MODES),data_policy=digest(DATA/'protocol.json'),
        original_protocol=digest(base.OUT/'protocol.json'),
        scripts={n:digest(Path(n)) for n in ['no_retrieval_depth_net.py','no_retrieval_depth_train.py',
            'no_retrieval_depth_data.py','no_retrieval_depth_start.py']},
        control='same pretrained 64 model. All branches include two-dimensional multiscale encoder with residual. Use same optimizer steps, augmentations and order. Additional supervision only on training split.',
        contrasts='context = no depth; depth_loss = depth labels with loss weight .06; visibility = depth loss and cumulative visibility feedback in place of two learned channels.',
        test='All arms frozen before validation. Primary visibility vs context gain >=.003 soft volume IoU, paired 95% lower >0, fewer mass ratios above 1.5, no more below 2/3, also improve on original model. CAD assessment separate.',
        guards='One job per idle A6000 after official inference release, 50 percent PyTorch cap, no writes to existing runs, no test or reference features in inference.')


def progress(folder,phase,**meta):
    publish(folder/'progress.json',dict(phase=phase,pid=os.getpid(),at=time.time(),**meta))


def check_data():
    ref=read(DATA/'summary.json')
    assert ref['n']==9223 and ref['passed'] and ref['protocol']==digest(DATA/'protocol.json')
    assert digest(DEPTH)==ref['depth']
    return digest(DATA/'summary.json')


def train(mode,h,x,y,ids):
    torch.manual_seed(SEED)
    rg=np.random.default_rng(SEED)
    root=OUT/mode
    d=check_data()
    label=torch.from_numpy(np.load(DEPTH,allow_pickle=False)).cuda()
    assert label.shape==(9256,8,64,64) and max(ids)<9256
    assert len(ids)==9223 and int(label.max())<=64
    net=DepthNet(mode)
    net.core.load_state_dict(load_file(str(W)))
    net=net.cuda().train()
    for m in net.modules():
        if isinstance(m,nn.Conv3d):m.to(memory_format=torch.channels_last_3d)
    groups=[dict(params=net.core.parameters()),dict(params=net.views.parameters()),dict(params=net.join.parameters())]
    opt=torch.optim.AdamW(groups,lr=RATE,weight_decay=.005)
    total=EPOCHS*((len(ids)+BATCH-1)//BATCH)
    assert total==3080
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,[RATE,WIDE,WIDE],total,pct_start=.1)
    start=time.time()
    torch.cuda.reset_peak_memory_stats()
    history=[]
    for ep in range(EPOCHS):
        order=rg.permutation(ids)
        kg=0.
        aux=0.
        for off in range(0,len(ids),BATCH):
            ix=torch.as_tensor(order[off:off+BATCH],device='cuda')
            k=int(rg.integers(16))
            im=cameras(x[ix],k)
            t=rotate(y[ix],k).float()/255.
            depth=cameras(label[ix,None],k).squeeze(1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                z,q=net(im,True)
            loss,sub=objective(mode,z,t,q,depth)
            if not torch.isfinite(loss):raise ArithmeticError('loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            kg+=float(loss.detach())*len(ix)
            aux+=float(sub)*len(ix)
            if sched.last_epoch in [1,5] or sched.last_epoch%50==0:
                progress(root,'train',step=sched.last_epoch,total=total,epoch=ep+1,
                    peak_gib=torch.cuda.max_memory_allocated()/2**30,elapsed=time.time()-start,
                    loss=kg/(off+len(ix)),aux_ce=aux/(off+len(ix)))
        history.append([kg/len(ids),aux/len(ids)])
    assert sched.last_epoch==total
    path=root/'field.safetensors'
    tmp=path.with_suffix('.pending')
    assert not path.exists() and not tmp.exists()
    save_file({k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()},str(tmp))
    tmp.replace(path)
    pin(root/'fit.json',dict(protocol=h,mode=mode,weights=digest(path),dataset=d,updates=total,history=history,
        peak_gib=torch.cuda.max_memory_allocated()/2**30,seconds=time.time()-start,params=sum(p.numel() for p in net.parameters())))
    progress(root,'sealed',step=total)


def evaluate(h,x,y,idx):
    s=read(OUT/'sealed.json')
    assert s['protocol']==h and s['dataset']==check_data()
    progress(OUT,'check')
    t=y[idx].float().cpu()/255.
    imgs=x[idx]
    scores={}
    for mode in ('initial',*MODES):
        if mode=='initial':
            path=W
            net=Fine()
        else:
            path=OUT/mode/'field.safetensors'
            net=DepthNet(mode)
        assert digest(path)==s['weights'][mode]
        net.load_state_dict(load_file(str(path)))
        net=net.cuda().eval()
        pred=field(net,imgs,'cuda')
        soft=torch.minimum(pred,t).sum((1,2,3))/torch.maximum(pred,t).sum((1,2,3))
        ratio=pred.sum((1,2,3))/t.sum((1,2,3))
        assert torch.isfinite(soft).all() and torch.isfinite(ratio).all()
        scores[mode]=dict(soft=soft.double().numpy(),ratio=ratio.double().numpy())
        del net
    assert abs(float(scores['initial']['soft'].mean())-read(ROOT/'summary.json')['new'])<.0002
    pin(OUT/'pairs.json',{k:{n:v.tolist() for n,v in r.items()} for k,r in scores.items()})
    sample=np.random.default_rng(42).integers(len(idx),size=(10000,len(idx)))
    def compare(k,ref):
        a,b=scores[k]['soft'],scores[ref]['soft']
        d=a-b
        return dict(delta=float(d.mean()),ci=np.quantile(d[sample].mean(1),[.025,.975]).tolist(),
            wins=int((d>1.e-6).sum()),losses=int((d< -1.e-6).sum()),high_loss=int(((b>=.78)&(d<-.08)).sum()))
    tab={}
    subset=scores['initial']['ratio']>1.5
    for k,r in scores.items():
        m=r['ratio']
        tab[k]=dict(soft=float(r['soft'].mean()),excess=int((m>1.5).sum()),short=int((m<2/3).sum()),
            prior_dense=float(r['soft'][subset].mean()) if subset.any() else None,
            versus={ref:compare(k,ref) for ref in ('initial','context','depth_loss') if k!=ref})
    a,b=tab['visibility'],tab['context']
    d=a['versus']['context']
    ok=d['delta']>=.003 and d['ci'][0]>0 and a['excess']<b['excess'] and a['short']<=b['short'] and a['soft']>tab['initial']['soft']
    pin(OUT/'summary.json',dict(n=len(idx),arms=tab,passed=ok,metric='auxiliary held-out soft overlap only; not CAD results',
        seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'pairs.json')))
    progress(OUT,'complete')


def main(mode):
    assert protocol()==read(OUT/'protocol.json')
    h=digest(OUT/'protocol.json')
    assert torch.cuda.device_count()==1 and 'A6000' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.50)
    assert torch.cuda.mem_get_info()[0]>40*2**30
    folder=OUT/mode if mode in MODES else OUT
    folder.mkdir(exist_ok=True)
    with (folder/'process.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            progress(folder,'loading')
            x,y,s=inputs()
            if mode in MODES:
                assert not (folder/'fit.json').exists()
                train(mode,h,x,y,s['train'])
            else:
                assert mode=='check' and not (OUT/'summary.json').exists()
                evaluate(h,x,y,s['check'])
        except Exception as exc:
            progress(folder,'attention_required',error=type(exc).__name__)
            raise


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    mode,=sys.argv[1:]
    assert mode in (*MODES,'check','freeze')
    if mode=='freeze':
        assert not os.environ.get('CUDA_VISIBLE_DEVICES')
        smoke()
        pin(OUT/'protocol.json',protocol())
    else:main(mode)

"""Frozen 64-cube prior. Cross residual range (4/16) with volume-normalized BCE."""
import fcntl,os,subprocess,sys,time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
import no_retrieval_detail_train as base
from no_retrieval_detail_net import Refine,lift,predict
from no_retrieval_fit64 import cameras,rotate,field,Fine,W,ROOT,CACHE
from iter44_loss import partial
from iter2_joint import pin
from bench_manifest import digest,read

OUT=ROOT.parent/'range64_v1'
ARMS={'r4':[4,False],'r16':[16,False],'r4_bce':[4,True],'r16_bce':[16,True]}
BCE=.05


def adjust(z,h,r):
    # Both ranges have unit derivative at zero, identical to the original head.
    return z.float()+r*torch.tanh(h.float()/r)


class Head(Refine):
    def __init__(self,r):
        super().__init__('aligned')
        self.r=r

    def forward(self,z,views):
        v=z.float()[:,None]
        p=v.sigmoid()
        x=views.transpose(1,2).reshape(-1,3,64,64).float()/255.
        f=lift(torch.cat([x,self.encoder(x).float()],1),self.grid,len(z))
        h=torch.cat([p,F.avg_pool3d(p,3,1,1),v.clamp(-10,10)*.1,f],1)
        return adjust(z,self.body(h.contiguous(memory_format=torch.channels_last_3d))[:,0],self.r)


def objective(z,y,extra):
    loss=partial(z,y)
    if not extra:return loss
    cost=F.binary_cross_entropy_with_logits(z,y,reduction='none').flatten(1).sum(1)
    return loss+BCE*(cost/y.flatten(1).sum(1).clamp_min(1)).mean()


def check():
    torch.set_num_threads(2)
    torch.manual_seed(base.SEED)
    z=torch.tensor([[-10.,10.,0.,0.]])
    y=torch.tensor([[1.,0.,.25,.75]])
    for r in (4,16):
        h=torch.zeros_like(z,requires_grad=True)
        out=adjust(z,h,r)
        assert torch.equal(z,out) and torch.equal(torch.autograd.grad(out.sum(),h)[0],torch.ones_like(z))
        high=adjust(z,torch.full_like(z,100.),r)
        assert (high-z).max()<=r and bool(high[0,0]>0)==(r==16)
        grads=[torch.autograd.grad(objective(adjust(z,h,r),y,e),h)[0] for e in (False,True)]
        expected=BCE*(z.sigmoid()-y)/y.sum()
        torch.testing.assert_close(grads[1]-grads[0],expected)
        assert grads[1][0,0]<grads[0][0,0]<0<grads[0][0,1]<grads[1][0,1]
        assert torch.isfinite(objective(z,torch.zeros_like(z),True))
    net=Head(4)
    with torch.no_grad():net.body[-1].weight.fill_(.03)
    raw=torch.randn(1,64,64,64)
    x=torch.randint(256,(1,3,8,64,64),dtype=torch.uint8)
    pred=net(raw,x)
    torch.testing.assert_close(pred,Refine.forward(net,raw,x),rtol=0,atol=0)
    objective(pred,raw.sigmoid(),True).backward()
    assert torch.isfinite(net.encoder[0].weight.grad).all() and net.encoder[0].weight.grad.abs().sum()>0
    print('OK: aligned identity, equal initial slope, range crossing, normalized BCE and backward')


def protocol():
    assert base.protocol()==read(base.OUT/'protocol.json')
    return dict(arms=ARMS,bce=BCE,detail=digest(base.OUT/'protocol.json'),data=digest(ROOT/'dataset.json'),
        teacher=digest(W),script=digest(Path(__file__)),seed=base.SEED,train=9223,check=382,
        epochs=base.EPOCHS,batch=base.BATCH,micro=base.MICRO,lr=base.LR,
        method='Aligned 64px. Prior and BN frozen. Add r*tanh(h/r). Optional sum BCEWithLogits per object divided by target mass (floor 1). Four yaws.',
        primary='r16_bce vs r4: +.002 soft with positive paired lower95, +.02 on initial excess, no more combined mass outliers. <3 initial good (>=.78) dropping >.08. Verify aligned replay within .0002 mean.',
        subsets='Fixed on unchanged prior: predicted/truth mass >1.5 or <2/3, soft <.50. Paired bootstrap seed 42, 10000 draws.')


def inputs(split):
    data=read(ROOT/'dataset.json')
    assert digest(ROOT/'indices.json')==data['indices']
    ids=read(ROOT/'indices.json')[split]
    assert (len(ids)==9223 and max(ids)<9256) if split=='train' else (len(ids)==382 and min(ids)>=9256)
    def take(k):
        path=CACHE/(k+'.npy')
        assert digest(path)==data['hashes'][k]
        a=np.load(path,allow_pickle=False,mmap_mode='r')
        return torch.from_numpy(a[ids]).cuda()
    return take('images'),take('fields')


def train(mode,prior):
    x,t=inputs('train')
    start=time.time()
    d=OUT/mode
    d.mkdir(exist_ok=True)
    torch.manual_seed(base.SEED)
    rg=np.random.default_rng(base.SEED)
    r,bce=ARMS[mode]
    model=Head(r).cuda()
    for m in model.modules():
        if isinstance(m,nn.Conv3d):m.to(memory_format=torch.channels_last_3d)
    opt=torch.optim.AdamW(model.parameters(),lr=base.LR,weight_decay=.005)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,base.LR,3080,pct_start=.1)
    history=[]
    for ep in range(base.EPOCHS):
        order=rg.permutation(len(x))
        total=0.
        for j in range(0,len(order),base.BATCH):
            idx=torch.as_tensor(order[j:j+base.BATCH],device='cuda')
            k=int(rg.integers(16))
            opt.zero_grad(set_to_none=True)
            for q in idx.split(base.MICRO):
                v=cameras(x[q],k)
                y=rotate(t[q],k).float()/255
                with torch.no_grad():z=prior(v)
                with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(z,v)
                cost=objective(pred,y,bce)
                if not torch.isfinite(cost):raise ArithmeticError('nonfinite loss')
                (cost*(len(q)/len(idx))).backward()
                total+=float(cost.detach())*len(q)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sch.step()
            if sch.last_epoch in (1,5) or sch.last_epoch%50==0:
                base.status(d,'fit',epoch=ep+1,step=sch.last_epoch,steps=3080,mean_loss=total/(j+len(idx)),
                            elapsed=time.time()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30)
        history.append(total/len(x))
    assert sch.last_epoch==3080 and not prior.training
    origin=load_file(str(W))
    assert all(torch.equal(v.cpu(),origin[k]) for k,v in prior.state_dict().items())
    target=d/'residual.safetensors'
    temp=target.with_suffix('.pending')
    assert not target.exists() and not temp.exists()
    save_file({k:v.cpu().contiguous() for k,v in model.state_dict().items()},str(temp))
    temp.replace(target)
    pin(d/'fit.json',dict(mode=mode,model=digest(target),protocol=digest(OUT/'protocol.json'),steps=3080,
        frozen=True,loss=history,elapsed=time.time()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))
    base.status(d,'sealed',steps=3080)


def signed():
    h=digest(OUT/'protocol.json')
    models={}
    for k in ARMS:
        fit=read(OUT/k/'fit.json')
        assert fit['mode']==k and fit['steps']==3080 and fit['protocol']==h and fit['frozen']
        models[k]=digest(OUT/k/'residual.safetensors')
        assert models[k]==fit['model']
    return dict(protocol=h,models=models)


def summarize(stats):
    s={k:np.asarray(v['soft']) for k,v in stats.items()}
    m={k:np.asarray(v['mass']) for k,v in stats.items()}
    masks={'all':np.ones(len(s['initial']),bool),'over':m['initial']>1.5,'under':m['initial']<2/3,'low':s['initial']<.50}
    counts={k:int(v.sum()) for k,v in masks.items()}
    assert counts==dict(all=382,over=33,under=8,low=36)
    rg=np.random.default_rng(42)
    draws={k:rg.integers(n,size=(10000,n)) for k,n in counts.items()}
    def compare(diff,k='all'):
        d=diff[masks[k]]
        return dict(delta=float(d.mean()),ci=np.quantile(d[draws[k]].mean(1),[.025,.975]).tolist(),
                    wins=int((d>1e-6).sum()),losses=int((d< -1e-6).sum()))
    tab={}
    for k,v in s.items():
        tab[k]=dict(soft=float(v.mean()),over=int((m[k]>1.5).sum()),under=int((m[k]<2/3).sum()),
            high_hurt=int(((s['initial']>=.78)&(v<s['initial']-.08)).sum()),
            subsets={i:float(v[a].mean()) for i,a in masks.items() if i!='all'},
            vs_initial=compare(v-s['initial']),vs_r4={i:compare(v-s['r4'],i) for i in masks})
    assert digest(base.OUT/'pairs.json')==read(base.OUT/'summary.json')['cases']
    gap=s['r4']-np.asarray(read(base.OUT/'pairs.json')['aligned']['soft'])
    replay=dict(delta=float(gap.mean()),mae=float(np.abs(gap).mean()),max_abs=float(np.abs(gap).max()))
    a,b=tab['r16_bce'],tab['r4']
    d=a['vs_r4']['all']
    ok=(abs(replay['delta'])<.0002 and d['delta']>=.002 and d['ci'][0]>0 and a['vs_r4']['over']['delta']>=.02
        and a['over']+a['under']<=b['over']+b['under'] and a['high_hurt']<3)
    return dict(n=counts,arms=tab,aligned_replay=replay,primary_pass=ok,
        range_with_bce=compare(s['r16_bce']-s['r4_bce']),bce_at16=compare(s['r16_bce']-s['r16']),
        interaction=compare((s['r16_bce']-s['r4_bce'])-(s['r16']-s['r4'])))


@torch.inference_mode()
def evaluate(prior):
    assert read(OUT/'sealed.json')==signed()
    x,y=inputs('check')
    t=y.float().cpu()/255
    stats={}
    for k in ['initial',*ARMS]:
        base.status(OUT,'evaluate',mode=k)
        if k=='initial':p=field(prior,x,'cuda')
        else:
            model=Head(ARMS[k][0]).eval()
            model.load_state_dict(load_file(str(OUT/k/'residual.safetensors')))
            p=predict(prior,model.cuda(),x,None,'cuda')
        assert p.shape==t.shape and torch.isfinite(p).all()
        soft=torch.minimum(p,t).sum((1,2,3))/torch.maximum(p,t).sum((1,2,3))
        mass=p.sum((1,2,3))/t.sum((1,2,3))
        stats[k]=dict(soft=soft.tolist(),mass=mass.tolist())
    pin(OUT/'pairs.json',stats)
    pin(OUT/'summary.json',dict(**summarize(stats),seal=digest(OUT/'sealed.json'),cases=digest(OUT/'pairs.json')))
    base.status(OUT,'complete')


def run(mode):
    assert protocol()==read(OUT/'protocol.json')
    assert torch.cuda.device_count()==1 and 'A6000' in torch.cuda.get_device_name(0)
    assert torch.cuda.mem_get_info()[0]>40*2**30
    torch.cuda.set_per_process_memory_fraction(.50)
    torch.set_num_threads(2)
    prior=Fine().eval()
    prior.load_state_dict(load_file(str(W)))
    prior=prior.cuda().requires_grad_(False)
    if mode=='evaluate':evaluate(prior)
    else:train(mode,prior)


def driver():
    pin(OUT/'protocol.json',protocol())
    left=[k for k in ARMS if not (OUT/k/'fit.json').exists()]
    while True:
        if not left:pin(OUT/'sealed.json',signed())
        cards=base.free()
        for _ in range(6):
            if cards:break
            time.sleep(2)
            cards=base.free()
        if not cards:
            base.status(OUT,'no_idle_gpu',pending=left or ['evaluate'])
            return
        jobs={}
        for k,i in zip(left or ['evaluate'],cards):
            with (OUT/f'{k}_{os.getpid()}.log').open('xb') as log:
                jobs[k]=(i,subprocess.Popen([sys.executable,'-Bu',__file__,k],stdin=subprocess.DEVNULL,
                    stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=i)))
        base.status(OUT,'training' if left else 'validation',workers={k:[i,p.pid] for k,(i,p) in jobs.items()})
        codes={k:p.wait() for k,(_,p) in jobs.items()}
        if any(codes.values()):
            base.status(OUT,'attention_required',codes=codes)
            return
        if not left:return
        left=[k for k in left if k not in jobs]


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    if sys.argv[1:]==['check']:check()
    elif sys.argv[1:]:
        mode,=sys.argv[1:]
        assert mode in (*ARMS,'evaluate')
        run(mode)
    else:
        assert not os.environ.get('CUDA_VISIBLE_DEVICES')
        OUT.mkdir(exist_ok=True,parents=True)
        with (OUT/'driver.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (OUT/'summary.json').exists():driver()

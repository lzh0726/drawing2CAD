"""Train a separate eight-view occupancy predictor, with no CAD bank at inference."""
import fcntl
import hashlib
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
from bench_manifest import RUN,SIM,lines,digest,read,publish
from iter2_joint import pin
from iter32_lift import GRID,lift
from iter32_net import Network
from iter44_loss import partial

OUT=RUN/'no_retrieval/material32_v2'
PREV=RUN/'iteration2'
CACHE=Path('/data/lzh/cache/cad_evoopt_v1')
BATCH=32
EPOCHS=16
W=OUT/'material.safetensors'


def block(a,b,k=3,s=1):
    return nn.Sequential(nn.Conv3d(a,b,k,stride=s,padding=(k-1)//2,bias=False),nn.BatchNorm3d(b),nn.SiLU())


class MaterialNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('grid',GRID,persistent=False)
        self.encode=nn.Sequential(nn.Conv2d(3,16,3,padding=1,bias=False),nn.BatchNorm2d(16),nn.SiLU(),
                                  nn.Conv2d(16,5,3,padding=1))
        self.stem=block(64,16,1)
        self.mid=nn.Sequential(block(16,32,2,2),block(32,32),block(32,32))
        self.deep=nn.Sequential(block(32,48,2,2),block(48,48),block(48,48),block(48,32,1))
        self.up=nn.Sequential(block(32,32),block(32,16,1))
        self.out=nn.Sequential(block(32,16,1),block(16,16),nn.Conv3d(16,1,1))

    def forward(self,x):
        b=len(x)
        images=x.reshape(b,3,8,32,32).transpose(1,2).reshape(-1,3,32,32).float()/255
        z=torch.cat((images,self.encode(images).float()),dim=1)
        maps=F.grid_sample(z,self.grid.repeat(b,1,1,1),align_corners=False)
        z=maps.reshape(b,64,32,32,32).contiguous(memory_format=torch.channels_last_3d)
        a=self.stem(z)
        c=self.mid(a)
        f=self.up(c+F.interpolate(self.deep(c),scale_factor=2,mode='trilinear',align_corners=False))
        skip=F.interpolate(f,scale_factor=2,mode='trilinear',align_corners=False)
        return self.out(torch.cat((a,skip),1)).squeeze(1).float()


def state(phase,**kw):
    publish(OUT/'state.json',dict(pid=os.getpid(),phase=phase,at=time.time(),**kw))


def dataset():
    # The manifest is used only to verify training membership, never to look up an answer.
    audit=read(SIM/'split_audit.json')
    approved=read(SIM/'retrieval/reference_pool_audit.json')
    assert audit['status']==approved['status']=='passed' and not any(audit['intersections'].values())
    assert digest(SIM/'pool_candidates.jsonl')==approved['parent_pool_sha256']==audit['pool_candidates_sha256']
    index=SIM/'retrieval/pool20k.jsonl'
    assert digest(index)==approved['pool20k_sha256']
    cohort=[r['id'] for r in lines(index)]
    assert len(set(cohort))==len(cohort)==20000 and set(cohort)<={r['id'] for r in lines(SIM/'pool_candidates.jsonl')}
    split=PREV/'learned_material_v2/split.json'
    assert digest(split)=='3244c2818c01e429c34d1ca72a2b126f2955e6973609d926f5c0a54336aae8ed'
    a=read(split)
    ids=a['train']+a['check']
    assert len(a['train'])==9256 and len(a['check'])==384 and len(set(ids))==9640
    g=CACHE/'material_grid_v2.npy'
    assert digest(g)==read(PREV/'material_retest/report.json')['grid']['grid']
    files=[CACHE/'registered_20k'/f'{n}.npy' for n in range(0,20000,400)]
    x=np.concatenate([np.load(p,allow_pickle=False) for p in files])[ids]
    y=np.load(g,mmap_mode='r',allow_pickle=False)[ids]
    assert x.shape==(9640,3,8192) and y.shape==(9640,32,32,32) and y.reshape(len(y),-1).any(1).all()
    assert x.dtype==y.dtype==np.uint8
    old=PREV/'partial_overlap/network.pt'
    assert digest(old)==read(PREV/'partial_overlap/fit.json')['weights']
    pin(OUT/'protocol.json',dict(train=9256,check=384,seed=42,epochs=EPOCHS,batch=BATCH,
        split=digest(split),dataset=digest(index),evaluation_ids_used=False,bank_at_inference=False,
        split_receipt=digest(SIM/'split_audit.json'),grids=digest(g),baseline=digest(old),
        view_features=hashlib.sha256(x.tobytes()).hexdigest(),lr=.002,
        scripts={s:digest(Path(s)) for s in ('no_retrieval_material.py','iter44_loss.py','iter32_lift.py','iter32_net.py','iter27_planes.py')},
        gate='Matched 384 mean soft grid overlap gain >=0.015, paired 95% lower >0. Also compare to incorrect camera order. No claim on CAD IoU.'))
    return torch.from_numpy(x),torch.from_numpy(y)


def train(model,x,y):
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.005)
    steps=EPOCHS*((len(x)+BATCH-1)//BATCH)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,.002,steps,pct_start=.08)
    rng=np.random.default_rng(42)
    start=time.time()
    for epoch in range(EPOCHS):
        order=rng.permutation(len(x))
        loss_sum=0.
        for off in range(0,len(x),BATCH):
            idx=order[off:off+BATCH]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=model(x[idx])
            loss=partial(out,y[idx].float()/255)
            if not torch.isfinite(loss):raise ArithmeticError('Nonfinite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            loss_sum+=float(loss.detach())*len(idx)
            if scheduler.last_epoch==1 or scheduler.last_epoch%50==0:
                state('fit',epoch=epoch+1,step=scheduler.last_epoch,total=steps,loss=loss_sum/(off+len(idx)),
                      seconds=time.time()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30)
        pin(OUT/'epochs'/f'{epoch+1}.json',dict(epoch=epoch+1,loss=loss_sum/len(x)))
    assert scheduler.last_epoch==steps
    pending=W.with_suffix('.pending')
    save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(pending))
    pending.replace(W)
    pin(OUT/'fit.json',dict(steps=steps,seconds=time.time()-start,weights=digest(W),parameters=sum(p.numel() for p in model.parameters()),
        peak_gib=torch.cuda.max_memory_allocated()/2**30,protocol=digest(OUT/'protocol.json')))


@torch.inference_mode()
def validate(x,y):
    assert digest(W)==read(OUT/'fit.json')['weights']
    model=MaterialNet()
    model.load_state_dict(load_file(str(W)),strict=True)
    model.cuda().eval()
    old=Network()
    old.load_state_dict(torch.load(PREV/'partial_overlap/network.pt',weights_only=True,map_location='cpu'))
    old.eval()
    y=y.float()/255
    def measure(v):
        inter=torch.minimum(v,y).flatten(1).sum(1)
        union=torch.maximum(v,y).flatten(1).sum(1)
        return (inter/union).numpy().astype(float)
    baseline=measure(torch.cat([old(lift(t)).sigmoid() for t in x.split(12)]))
    assert abs(baseline.mean()-.66169326)<.0001
    def pred(inp):
        return measure(torch.cat([model(t.cuda()).sigmoid().cpu() for t in inp.split(16)]))
    correct=pred(x)
    incorrect=pred(x.reshape(-1,3,8,32,32)[:,:,[6,2,3,7,1,4,5,0]].reshape_as(x))
    d=correct-baseline
    idx=np.random.default_rng(42).integers(len(d),size=(10000,len(d)))
    ci=np.quantile(d[idx].mean(1),[.025,.975]).tolist()
    pin(OUT/'summary.json',dict(n=len(d),split='training-only auxiliary holdout',metric='soft grid intersection over union, not OCCT',
        old=float(baseline.mean()),new=float(correct.mean()),permuted=float(incorrect.mean()),
        delta=float(d.mean()),ci95=ci,gain=int((d>0).sum()),hurt=int((d<0).sum()),
        passed=bool(d.mean()>=.015 and ci[0]>0 and correct.mean()>incorrect.mean()),weights=digest(W),protocol=digest(OUT/'protocol.json')))
    state('completed')


def main():
    torch.set_num_threads(4)
    with torch.no_grad():
        check=MaterialNet().eval()(torch.zeros(2,3,8192))
        assert check.shape==(2,32,32,32) and torch.isfinite(check).all()
    torch.manual_seed(42)
    assert torch.cuda.device_count()==1 and 'A6000' in torch.cuda.get_device_name() and torch.cuda.mem_get_info()[0]>35*2**30
    torch.cuda.set_per_process_memory_fraction(.45)
    state('verify')
    x,y=dataset()
    if not (OUT/'fit.json').exists():
        model=MaterialNet().cuda()
        for m in model.modules():
            if isinstance(m,nn.Conv3d):m.to(memory_format=torch.channels_last_3d)
        train(model,x[:-384].cuda(),y[:-384].cuda())
    state('fixed_check')
    validate(x[-384:],y[-384:])


if __name__=='__main__':
    os.umask(0o077)
    assert __debug__
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()

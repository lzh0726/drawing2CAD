"""Image-only 64-cubed material prediction and frozen CAD synthesis pilot."""
import os
import sys
import fcntl
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from bench_manifest import RUN,read,digest,publish
from iter2_joint import pin
from iter32_lift import GRID
from iter44_loss import partial
from camera_symmetry import ORIENTATIONS
from no_retrieval_data64 import ROOT,CACHE,image
from no_retrieval_material import MaterialNet,block,W as OLD,OUT as ORIGINAL
W=ROOT/'field.safetensors'
BATCH=24
EPOCHS=20


class Fine(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('screen',GRID,persistent=False)
        self.conv=nn.Sequential(nn.Conv2d(3,24,3,padding=1,bias=False),nn.BatchNorm2d(24),nn.SiLU(),
            nn.Conv2d(24,24,3,padding=1,bias=False),nn.BatchNorm2d(24),nn.SiLU(),nn.Conv2d(24,13,3,padding=1))
        self.early=nn.Sequential(block(128,32,1),block(32,24))
        self.coarse=nn.Sequential(block(24,40,2,2),block(40,40),block(40,40))
        self.deep=nn.Sequential(block(40,64,2,2),block(64,64),block(64,64),block(64,40,1))
        self.up=nn.Sequential(block(40,40),block(40,24,1))
        self.finish=nn.Sequential(block(48,32,1),block(32,24),nn.Conv3d(24,8,1))

    def forward(self,x):
        b=len(x)
        v=x.transpose(1,2).reshape(-1,3,64,64).float()/255.
        inp=torch.cat([v,self.conv(v).float()],dim=1)
        xyz=F.grid_sample(inp,self.screen.repeat(b,1,1,1),align_corners=False)
        a=self.early(xyz.reshape(b,128,32,32,32).contiguous(memory_format=torch.channels_last_3d))
        mid=self.coarse(a)
        up=self.up(mid+F.interpolate(self.deep(mid),scale_factor=2,mode='trilinear',align_corners=False))
        features=torch.cat((a,F.interpolate(up,scale_factor=2,mode='trilinear',align_corners=False)),dim=1)
        z=self.finish(features).float().reshape(b,2,2,2,32,32,32)
        return z.permute(0,4,1,5,2,6,3).reshape(b,64,64,64)


def cameras(x,k):
    _,mx,mz,idx=ORIENTATIONS[k]
    v=x[:,:,idx]
    if mx:v=v.flip(-1)
    if mz:v=v.flip(-2)
    return v


def rotate(g,k,inverse=False):
    deg,mx,mz,_=ORIENTATIONS[k]
    r=deg//90
    if inverse:g=torch.rot90(g,-r,(1,2))
    if mx:g=g.flip(1)
    if mz:g=g.flip(3)
    return g if inverse else torch.rot90(g,r,(1,2))


def verify():
    from iter27_planes import SCREEN
    t=torch.zeros(1,32,32,32)
    t[0,4,10,21]=1
    p=np.array([4,10,21])-15.5
    for k,(_,mx,mz,idx) in enumerate(ORIENTATIONS):
        b=rotate(t,k)
        xyz=torch.nonzero(b)[0,1:].numpy()-15.5
        assert torch.equal(rotate(b,k,True),t)
        assert np.allclose(SCREEN@xyz,(SCREEN[idx]@p)*[(-1 if mx else 1),(-1 if mz else 1)])
    with torch.no_grad():
        v=Fine().eval()(torch.zeros(1,3,8,64,64,dtype=torch.uint8))
        assert v.shape==(1,64,64,64) and torch.isfinite(v).all()


def status(phase,**kw):
    publish(ROOT/'state.json',dict(pid=os.getpid(),at=time.time(),phase=phase,**kw))


def inputs():
    d=read(ROOT/'dataset.json')
    assert digest(ROOT/'indices.json')==d['indices'] and d['protocol']==digest(ROOT/'dataset_protocol.json')
    ids=read(ROOT/'indices.json')
    assert len(ids['train'])==d['train'] and len(ids['check'])==d['check']
    assert not set(ids['train'])&set(ids['check'])
    def data(key):
        p=CACHE/(key+'.npy')
        assert digest(p)==d['hashes'][key]
        return torch.from_numpy(np.load(p,allow_pickle=False)).cuda()
    x,y=data('images'),data('fields')
    assert x.shape==(9640,3,8,64,64) and y.shape==(9640,64,64,64)
    return x,y,ids


def train(x,y,ids):
    net=Fine().cuda()
    for m in net.modules():
        if isinstance(m,nn.Conv3d):m.to(memory_format=torch.channels_last_3d)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.005)
    steps=EPOCHS*((len(ids)+BATCH-1)//BATCH)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,.002,steps,pct_start=.08)
    rg=np.random.default_rng(42)
    start=time.time()
    for ep in range(EPOCHS):
        order=rg.permutation(ids)
        total=0.
        for off in range(0,len(ids),BATCH):
            keys=order[off:off+BATCH]
            idx=torch.as_tensor(keys,device='cuda')
            k=int(rg.integers(16))
            obs,tgt=cameras(x[idx],k),rotate(y[idx],k).float()/255
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                z=net(obs)
            loss=partial(z,tgt)
            if not torch.isfinite(loss):raise ArithmeticError('nonfinite occupancy loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sch.step()
            total+=float(loss.detach())*len(keys)
            if sch.last_epoch in (1,5) or not sch.last_epoch%50:
                status('fit',step=sch.last_epoch,steps=steps,epoch=ep+1,loss=total/(off+len(keys)),
                    peak_gib=torch.cuda.max_memory_allocated()/2**30,seconds=time.time()-start)
        pin(ROOT/'epochs'/f'{ep+1}.json',dict(loss=total/len(ids),epoch=ep+1))
    assert sch.last_epoch==steps
    temp=W.with_suffix('.pending')
    save_file({k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()},str(temp))
    temp.replace(W)
    pin(ROOT/'fit.json',dict(steps=steps,parameters=sum(p.numel() for p in net.parameters()),seconds=time.time()-start,
        peak_gib=torch.cuda.max_memory_allocated()/2**30,weights=digest(W),protocol=digest(ROOT/'protocol.json')))


@torch.inference_mode()
def field(net,x,device,aug=True):
    vals=[]
    for v in x.split(12 if device=='cuda' else 3):
        v=v.to(device)
        def view(k):
            return rotate(net(cameras(v,k)).sigmoid(),k,True)
        vals.append((sum(view(k) for k in (0,1,2,3))/4 if aug else view(0)).cpu())
    return torch.cat(vals)


def load(device):
    r=read(ROOT/'fit.json')
    assert r['weights']==digest(W) and r['protocol']==digest(ROOT/'protocol.json')
    net=Fine().eval()
    net.load_state_dict(load_file(str(W)),strict=True)
    return net.to(device)


@torch.inference_mode()
def validate(x,y,idx):
    net=load('cuda')
    y=y[idx].float().cpu()/255
    x=x[idx]
    assert digest(OLD)==read(ORIGINAL/'summary.json')['weights']
    prev=MaterialNet().eval()
    prev.load_state_dict(load_file(str(OLD)),strict=True)
    prev.cuda()
    folders=Path('/data/lzh/cache/cad_evoopt_v1/registered_20k')
    split=RUN/'iteration2/learned_material_v2/split.json'
    assert digest(split)==read(ORIGINAL/'protocol.json')['split']
    idx0=np.array(read(split)['check'])[np.array(idx)-9256]
    x0=np.stack([np.load(folders/f'{i//400*400}.npy',mmap_mode='r',allow_pickle=False)[i%400].copy() for i in idx0])
    old=torch.cat([prev(v.cuda()).sigmoid().cpu() for v in torch.from_numpy(x0).split(16)])
    def metric(v,truth=y):
        return (torch.minimum(v,truth).flatten(1).sum(1)/torch.maximum(v,truth).flatten(1).sum(1)).double().numpy()
    z=field(net,x,'cuda')
    def shrink(grid):return F.avg_pool3d(grid.unsqueeze(1),2).squeeze(1)
    coarse=metric(old,shrink(y))
    match=metric(shrink(z),shrink(y))
    prior=metric(F.interpolate(old.unsqueeze(1),scale_factor=2,mode='trilinear',align_corners=False).squeeze(1))
    nearest=metric(F.interpolate(old.unsqueeze(1),scale_factor=2,mode='nearest').squeeze(1))
    baseline=np.maximum(prior,nearest)
    correct=metric(z)
    single=metric(field(net,x,'cuda',False))
    shuffled=metric(field(net,x[:,:,[6,2,3,7,1,4,5,0]],'cuda'))
    delta=correct-baseline
    boot=np.random.default_rng(42).integers(len(idx),size=(10000,len(idx)))
    ci=np.quantile(delta[boot].mean(1),[.025,.975]).tolist()
    pin(ROOT/'summary.json',dict(split='auxiliary training split only',metric='soft volume overlap, not CAD score',
        n=len(idx),old_at32=float(coarse.mean()),new_at32=float(match.mean()),old_linear=float(prior.mean()),
        old_nearest=float(nearest.mean()),old_oracle=float(baseline.mean()),without_tta=float(single.mean()),
        new=float(correct.mean()),wrong_camera=float(shuffled.mean()),gain=int((delta>0).sum()),hurt=int((delta<0).sum()),
        delta=float(delta.mean()),ci95=ci,weights=digest(W),protocol=digest(ROOT/'protocol.json'),
        passed=bool(delta.mean()>.015 and ci[0]>0 and correct.mean()>shuffled.mean())))
    status('complete')


@torch.inference_mode()
def predict(rows):
    assert read(ROOT/'summary.json')['passed']
    torch.set_num_threads(6)
    net=load('cpu')
    x=torch.from_numpy(np.stack([image(r)[0] for r in rows]))
    return field(net,x,'cpu').numpy(),digest(W)


def main():
    status('check')
    torch.set_num_threads(4)
    assert torch.cuda.device_count()==1 and 'A6000' in torch.cuda.get_device_name(0) and torch.cuda.mem_get_info()[0]>36*2**30
    torch.cuda.set_per_process_memory_fraction(.55)
    verify()
    torch.manual_seed(42)
    x,y,ids=inputs()
    pin(ROOT/'protocol.json',dict(train=len(ids['train']),check=len(ids['check']),split=digest(ROOT/'dataset.json'),
        reference=digest(OLD),grid=64,epochs=EPOCHS,batch=BATCH,seed=42,one_cycle_lr=.002,
        augmentation='16 projection-consistent reflections and yaw rotations, 4 yaw predictions averaged at inference',
        test='384 prior check minus registration rejects. Beat stronger per-case interpolated baseline by >.015 with positive lower bound. Camera control.',
        scripts={s:digest(Path(s)) for s in ('no_retrieval_fit64.py','no_retrieval_data64.py','no_retrieval_material.py',
            'iter32_lift.py','iter44_loss.py','camera_symmetry.py','no_retrieval_programs.py')}))
    if not (ROOT/'fit.json').exists():train(x,y,ids['train'])
    status('validate')
    validate(x,y,ids['check'])


if __name__=='__main__':
    os.umask(0o077)
    assert __debug__
    if sys.argv[1:]==['check']:
        torch.set_num_threads(3)
        verify()
        print('checked camera mapping and tensor sizes')
    else:
        with (ROOT/'fit.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (ROOT/'summary.json').exists():main()

"""Verify nominally identical aligned/residual runs on the same auxiliary images."""
import os,time,fcntl
from pathlib import Path
import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file
from no_retrieval_range_train import Head,objective,base,inputs,OUT as RANGE
from no_retrieval_detail_net import Refine,predict
from no_retrieval_fit64 import cameras,rotate,load,ROOT
from iter2_joint import pin
from bench_manifest import read,digest

OUT=RANGE.parent/'range_replay_v1'


def fingerprint(xs):
    import hashlib
    h=hashlib.sha256()
    for z in xs:h.update(z.detach().cpu().contiguous().numpy())
    return h.hexdigest()


def run():
    assert torch.cuda.device_count()==1 and 'A6000' in torch.cuda.get_device_name(0)
    assert torch.cuda.mem_get_info()[0]>40*2**30
    torch.cuda.set_per_process_memory_fraction(.5)
    torch.set_num_threads(2)
    pin(OUT/'protocol.json',dict(old=digest(base.OUT/'summary.json'),new=digest(RANGE/'summary.json'),
        script=digest(Path(__file__)),n=382,repeat=3,steps=64,seed=base.SEED,
        purpose='Same data and augmentation, same weights evaluated under both implementations. Three matched short trajectories: aligned, r4, r4. No deployment.'))
    prior=load('cuda').requires_grad_(False)
    xt,_=inputs('check')
    checks={}
    for folder,k in ((base.OUT,'aligned'),(RANGE,'r4')):
        path=folder/k/'residual.safetensors'
        assert digest(path)==read(folder/'sealed.json')['models'][k]
        vals=[]
        for model in [Refine('aligned'),Head(4)]:
            model.load_state_dict(load_file(str(path)))
            vals.append(predict(prior,model.cuda().eval(),xt,None,'cuda'))
        checks[k]=dict(max_abs=float((vals[0]-vals[1]).abs().max()),mae=float((vals[0]-vals[1]).abs().mean()))
    del xt,vals,_
    x,y=inputs('train')
    ids=np.array(read(ROOT/'indices.json')['train'])
    a,b=(np.random.default_rng(base.SEED) for _ in (1,2))
    for _ in range(base.EPOCHS):
        assert np.array_equal(a.permutation(ids.tolist()),ids[b.permutation(len(ids))])
        assert [int(a.integers(16)) for j in range(385)]==[int(b.integers(16)) for j in range(385)]
    def fit(name):
        torch.manual_seed(base.SEED)
        rg=np.random.default_rng(base.SEED)
        m=(Refine('aligned') if name=='aligned' else Head(4)).cuda()
        for module in m.modules():
            if isinstance(module,nn.Conv3d):module.to(memory_format=torch.channels_last_3d)
        opt=torch.optim.AdamW(m.parameters(),lr=base.LR,weight_decay=.005)
        sch=torch.optim.lr_scheduler.OneCycleLR(opt,base.LR,3080,pct_start=.1)
        bits={'start':fingerprint(m.parameters())}
        order=rg.permutation(len(x))
        for j in range(64):
            batch=order[j*24:j*24+24]
            k=int(rg.integers(16))
            opt.zero_grad(set_to_none=True)
            for q in torch.as_tensor(batch,device='cuda').split(6):
                inp=cameras(x[q],k)
                tgt=rotate(y[q],k).float()/255
                with torch.no_grad():z=prior(inp)
                with torch.autocast('cuda',dtype=torch.bfloat16):v=m(z,inp)
                cost=objective(v,tgt,False)
                (cost*.25).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sch.step()
            if j in (0,1,4,15,31,63):bits[str(j+1)]=fingerprint(m.parameters())
        return bits,torch.cat([p.detach().cpu().flatten() for p in m.parameters()])
    rec={}
    w={}
    for k in ['aligned','r4a','r4b']:
        base.status(OUT,'trajectory',mode=k)
        rec[k],w[k]=fit(k)
    assert len({v['start'] for v in rec.values()})==1
    def compare(a,b):
        return dict(different_at=[k for k in rec[a] if rec[a][k]!=rec[b][k]],max_abs=float((w[a]-w[b]).abs().max()))
    # Ask PyTorch directly whether deterministic backward is supported on this path.
    op='supported'
    torch.use_deterministic_algorithms(True)
    try:
        h=torch.ones(1,1,6,6,device='cuda',requires_grad=True)
        grid=torch.ones(1,4,4,2,device='cuda')*.1
        torch.nn.functional.grid_sample(h,grid,align_corners=False).sum().backward()
    except RuntimeError as e:
        if 'deterministic' not in str(e) or 'grid' not in str(e):raise
        op='grid_sample backward flagged nondeterministic by torch'
    finally:
        torch.use_deterministic_algorithms(False)
    pin(OUT/'summary.json',dict(replay=checks,matching_orders=True,initial_equal=True,aligned_vs_r4=compare('aligned','r4a'),
        r4_repeat=compare('r4a','r4b'),grid=op,protocol=digest(OUT/'protocol.json')))
    base.status(OUT,'complete')


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'audit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
        if not (OUT/'summary.json').exists():run()

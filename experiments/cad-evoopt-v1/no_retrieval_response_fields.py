"""Run the frozen networks; two separate modes keep CAD predictions and auxiliary labels apart."""
import fcntl,os,sys,time
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from no_retrieval_response import OUT,CACHE,ROOT,REPLAY,DEPTH,MODES,policy,rows_and_records,save_array
from no_retrieval_fit64 import W,field,Fine,inputs,image
from no_retrieval_depth_net import DepthNet
from bench_manifest import digest,read,publish
from iter2_joint import pin

KEYS=('original','adaptive','visibility')


def networks():
    assert policy()==read(OUT/'protocol.json')
    assert read(ROOT/'depth_sign_v1/summary.json')['passed']
    a,b=[read(p/'sealed.json') for p in (REPLAY,DEPTH)]
    for d,s in [(REPLAY,a),(DEPTH,b)]:
        assert s['protocol']==digest(d/'protocol.json') and read(d/'summary.json')['seal']==digest(d/'sealed.json')
    assert a['trained']['original']==b['weights']['initial']==digest(W)
    nets={'original':W}
    for k in MODES:
        if k in a['trained']:folder,h=REPLAY,a['trained'][k]
        else:folder,h=DEPTH,b['weights'][k]
        p=folder/k/'field.safetensors'
        assert digest(p)==h==read(folder/k/'fit.json')['weights']
        nets[k]=p
    return nets


def infer(k,path,x,device):
    net=DepthNet(k) if k in MODES[3:] else Fine()
    net.load_state_dict(load_file(str(path)),strict=True)
    a=field(net.eval().to(device),x,device)
    assert a.shape==(len(x),64,64,64) and torch.isfinite(a).all()
    return a


def datafile(k):return CACHE/'fields'/(k+'.npy')


def dev():
    torch.set_num_threads(5)
    rows,_=rows_and_records()
    weights=networks()
    x=torch.from_numpy(np.stack([image(r)[0] for r in rows]))
    sig=dict(protocol=digest(OUT/'protocol.json'),script=digest(Path(__file__)),order=[r['id'] for r in rows],
        weights={k:digest(p) for k,p in weights.items()},fields={})
    kept=[]
    for k,p in weights.items():
        publish(OUT/'field_state.json',dict(phase='forward',mode=k,pid=os.getpid()))
        z=infer(k,p,x,'cpu')
        if k in KEYS:kept.append(z)
        save_array(datafile(k),z.numpy())
        sig['fields'][k]=digest(datafile(k))
    assert len(kept)==3
    save_array(datafile('median'),torch.stack(kept).median(0).values.numpy())
    sig['fields']['median']=digest(datafile('median'))
    pin(OUT/'fields.json',sig)
    publish(OUT/'field_state.json',dict(phase='complete',pid=os.getpid()))


def auxiliary():
    torch.set_num_threads(2)
    assert torch.cuda.device_count()==1 and 'A6000' in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction(.45)
    assert torch.cuda.mem_get_info()[0]>40*2**30
    weights=networks()
    pin(OUT/'aux_protocol.json',dict(policy=digest(OUT/'protocol.json'),script=digest(Path(__file__)),source=[digest(d/'sealed.json') for d in [REPLAY,DEPTH]],
         n=382,arms=[*KEYS,'mean','median'],primary='predefined median vs original. Descriptive validation only, no OCCT and no model selection.'))
    x,y,s=inputs()
    idx=s['check']
    assert len(idx)==382 and min(idx)>=9256
    obs=x[idx]
    del x
    kept=[infer(k,weights[k],obs,'cuda') for k in KEYS]
    a=torch.stack(kept)
    preds={**dict(zip(KEYS,kept)),'mean':a.mean(0),'median':a.median(0).values}
    v=y[idx].cpu().float()/255
    tab={}
    rng=np.random.default_rng(42).integers(len(v),size=(10000,len(v)))
    for k,p in preds.items():
        ov=(torch.minimum(v,p).sum((1,2,3))/torch.maximum(v,p).sum((1,2,3))).double().numpy()
        if k=='original':base=ov
        delta=ov-base
        rate=(p.sum((1,2,3))/v.sum((1,2,3))).numpy()
        tab[k]=dict(soft=float(ov.mean()),delta=float(delta.mean()),ci=np.quantile(delta[rng].mean(1),[.025,.975]).tolist(),
            wins=int((delta>1e-6).sum()),losses=int((delta< -1e-6).sum()),high_loss=int(((base>=.78)&(delta<-.08)).sum()),
            excess=int((rate>1.5).sum()),short=int((rate<2/3).sum()),tail=float(np.sort(ov)[:38].mean()))
    for name,src,tag in [('original',DEPTH,'initial'),('adaptive',REPLAY,'adaptive'),('visibility',DEPTH,'visibility')]:
        assert abs(tab[name]['soft']-read(src/'summary.json')['arms'][tag]['soft'])<.0002
    pin(OUT/'aux_fusion.json',dict(n=382,arms=tab,policy=digest(OUT/'aux_protocol.json')))


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    cmd,=sys.argv[1:]
    assert cmd in ['dev','auxiliary']
    with (OUT/(cmd+'.lock')).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if cmd=='dev':
            assert not os.environ.get('CUDA_VISIBLE_DEVICES')
            if not (OUT/'fields.json').exists():dev()
        elif not (OUT/'aux_fusion.json').exists():auxiliary()

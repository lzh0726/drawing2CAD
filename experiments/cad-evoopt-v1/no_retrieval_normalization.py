"""Ablate running statistics without gradients, training pixels only for calibration."""
from pathlib import Path
import sys,os,fcntl,subprocess,time
from bench_manifest import RUN,read,digest,publish
from iter2_joint import pin

HOME=RUN/'no_retrieval'
OUT=HOME/'normalization_v1'
KEYS=('original','continued','adaptive','visibility')


def status(phase,**kw):
    publish(OUT/'progress.json',dict(pid=os.getpid(),phase=phase,at=time.time(),**kw))


def params():
    from no_retrieval_response_fields import networks
    weights=networks()
    return dict(modes=list(KEYS),weights={k:digest(weights[k]) for k in KEYS},
        source=digest(Path(__file__)),dataset=digest(HOME/'material64_v1/dataset.json'),
        seed=4262,n=960,batch=24,recipe='960 training-only rows. Four yaw passes. Re-estimate cumulative BN moments only. Fixed frozen weights. Counterfactual original and continued swap running stats.',
        primary='Visibility recalibrated vs same weights: soft overlap +.003 with positive paired CI lower, no increase in shortfalls and no increase in excess. Compare to original and all controls.',
        evaluation='Auxiliary 382; all prediction hashes must be sealed before scoring. Not an independent CAD benchmark.')


def worker(name):
    import numpy as np
    import torch
    from safetensors.torch import load_file,save_file
    from no_retrieval_fit64 import Fine,field,cameras,ROOT,CACHE
    from no_retrieval_depth_net import DepthNet
    from no_retrieval_response_fields import networks
    assert torch.cuda.device_count()==1 and 'A6000' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.40)
    assert torch.cuda.mem_get_info()[0]>40*2**30
    rule=read(OUT/'protocol.json')
    assert rule==params()
    base=OUT/name
    base.mkdir(exist_ok=True)
    meta=read(ROOT/'dataset.json')
    assert digest(ROOT/'indices.json')==meta['indices']
    assert digest(CACHE/'images.npy')==meta['hashes']['images']
    idx=read(ROOT/'indices.json')
    train=np.random.default_rng(rule['seed']).choice(idx['train'],size=rule['n'],replace=False)
    assert max(train)<9256<=min(idx['check']) and len(idx['check'])==382
    obs=np.load(CACHE/'images.npy',mmap_mode='r',allow_pickle=False)
    fitting=torch.from_numpy(obs[train]).cuda()
    val=torch.from_numpy(obs[idx['check']]).cuda()
    paths=networks()
    net=DepthNet(name) if name=='visibility' else Fine()
    net.load_state_dict(load_file(str(paths[name])))
    net=net.eval().cuda()
    immutable={k:a.detach().clone() for k,a in net.named_parameters()}
    buffers={k for k,x in net.named_buffers() if k.endswith(('running_mean','running_var','num_batches_tracked'))}
    def verify():
        assert all(torch.equal(immutable[k],a) for k,a in net.named_parameters())
    preds={}
    def run(tag):
        verify()
        pred=field(net.eval(),val,'cuda')
        assert torch.isfinite(pred).all()
        p=HOME_CACHE/name/(tag+'.npy')
        p.parent.mkdir(exist_ok=True,parents=True)
        with p.open('xb') as fp:np.save(fp,pred.numpy(),allow_pickle=False)
        preds[tag]=digest(p)
        publish(base/'progress.json',dict(stage=tag,pid=os.getpid()))
    with torch.no_grad():
        run('direct')
        if name in ('original','continued'):
            alt='original' if name=='continued' else 'continued'
            state=load_file(str(paths[alt]))
            assert buffers and buffers<=set(state)
            for k,v in net.named_buffers():
                if k in buffers:v.copy_(state[k])
            run('swap')
        # BatchNorm modules alone use batch statistics. Every batch is the same size.
        layers=[m for m in net.modules() if isinstance(m,(torch.nn.BatchNorm2d,torch.nn.BatchNorm3d))]
        for m in layers:
            m.reset_running_stats()
            m.momentum=None
            m.train()
        for q in fitting.split(rule['batch']):
            assert len(q)==rule['batch']
            for k in range(4):net(cameras(q,k))
        assert all(int(m.num_batches_tracked)==160 for m in layers)
        state={k:t.cpu() for k,t in net.named_buffers() if k in buffers}
        assert all(torch.isfinite(t).all() for t in state.values())
        save_file(state,str(base/'moments.safetensors'))
        run('calibrated')
    pin(base/'seal.json',dict(mode=name,policy=digest(OUT/'protocol.json'),moments=digest(base/'moments.safetensors'),
        predictions=preds,training_count=len(train),batches=160,unchanged_weights=True))


HOME_CACHE=Path('/data/lzh/cache/cad_evoopt_v1/no_retrieval/normalization_v1')


def evaluate():
    import numpy as np
    from no_retrieval_data64 import ROOT,CACHE
    sig=read(OUT/'sealed.json')
    items=read(ROOT/'indices.json')['check']
    assert digest(CACHE/'fields.npy')==read(ROOT/'dataset.json')['hashes']['fields']
    truth=np.load(CACHE/'fields.npy',mmap_mode='r',allow_pickle=False)[items].astype(np.float32)/255.
    public={}
    data={}
    for mode in KEYS:
        seal=sig['arms'][mode]
        for tag,h in seal['predictions'].items():
            p=HOME_CACHE/mode/(tag+'.npy')
            assert digest(p)==h
            x=np.load(p,mmap_mode='r',allow_pickle=False)
            score=np.minimum(x,truth).sum((1,2,3),dtype=np.float64)/np.maximum(x,truth).sum((1,2,3),dtype=np.float64)
            ratio=x.sum((1,2,3),dtype=np.float64)/truth.sum((1,2,3),dtype=np.float64)
            data[mode,tag]=(score,ratio)
    base=read(HOME/'material64_replay_v1/summary.json')['arms']
    base['visibility']=read(HOME/'material64_depth_v1/summary.json')['arms']['visibility']
    for k in KEYS:assert abs(base[k]['soft']-data[k,'direct'][0].mean())<.0002
    sample=np.random.default_rng(42).integers(len(truth),size=(10000,len(truth)))
    initial=data['original','direct'][0]
    bad=data['visibility','direct'][0]<initial-.08
    for (mode,tag),(s,m) in data.items():
        key=mode+'_'+tag
        d=s-data[mode,'direct'][0]
        public[key]=dict(soft=float(s.mean()),excess=int((m>1.5).sum()),short=int((m<2/3).sum()),
            high_hurt=int(((initial>=.78)&(s<initial-.08)).sum()),delta=float(d.mean()),
            ci=np.quantile(d[sample].mean(1),[.025,.975]).tolist(),losses=int((d< -1e-6).sum()),
            wins=int((d>1e-6).sum()),drop_08=int((s<initial-.08).sum()),worst38=float(np.sort(s)[:38].mean()),
            vis_loss_subset=float(s[bad].mean()) if bad.any() else None)
    pin(OUT/'cases.json',{k+'_'+t:dict(soft=s.tolist(),ratio=m.tolist()) for (k,t),(s,m) in data.items()})
    a,b=public['visibility_calibrated'],public['visibility_direct']
    good=a['delta']>=.003 and a['ci'][0]>0 and a['excess']<=b['excess'] and a['short']<=b['short']
    pin(OUT/'summary.json',dict(n=len(items),arms=public,primary_pass=good,seal=digest(OUT/'sealed.json'),cases=digest(OUT/'cases.json')))
    status('complete',n=len(items))


def idle():
    def query(arg):return subprocess.check_output(['nvidia-smi',arg,'--format=csv,noheader,nounits']).decode().splitlines()
    used=query('--query-compute-apps=gpu_uuid')
    g=[v.split(',') for v in query('--query-gpu=index,name,memory.free,utilization.gpu,uuid')]
    assert len(g)==4 and all('A6000' in x[1] for x in g)
    return [i for i,_,free,u,uid in g if int(free)>46500 and int(u)<15 and uid.strip() not in used]


def start():
    status('prepare')
    pin(OUT/'protocol.json',params())
    pending=[k for k in KEYS if not (OUT/k/'seal.json').exists()]
    while pending:
        jobs={}
        for i,name in zip(idle(),pending):
            env=os.environ.copy()
            env['CUDA_VISIBLE_DEVICES']=i
            with (OUT/(name+'.log')).open('xb') as log:
                jobs[name]=subprocess.Popen([sys.executable,'-Bu',str(Path(__file__)),name],env=env,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        if not jobs:
            status('no_idle_gpu',pending=pending)
            return
        status('predict',jobs={k:p.pid for k,p in jobs.items()})
        codes=[p.wait() for p in jobs.values()]
        assert not any(codes)
        pending=[k for k in pending if k not in jobs]
    seals={k:read(OUT/k/'seal.json') for k in KEYS}
    assert all(s['policy']==digest(OUT/'protocol.json') and s['mode']==k for k,s in seals.items())
    pin(OUT/'sealed.json',dict(arms=seals,policy=digest(OUT/'protocol.json')))
    status('score')
    evaluate()


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    if sys.argv[1:]:
        assert len(sys.argv)==2 and sys.argv[1] in KEYS
        worker(sys.argv[1])
    else:
        with (OUT/'run.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (OUT/'summary.json').exists():start()

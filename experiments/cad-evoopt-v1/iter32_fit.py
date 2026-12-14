"""Train-only experiment: can eight ordered images help choose between CAD neighbors?"""
import fcntl,os,time
from pathlib import Path
import numpy as np
import torch
from bench_manifest import read,digest,publish
from iter2_joint import pin
from iter32_screen import OUT as SCREEN,GRIDS,PAIRS,NFIT,inputs,summary
from iter32_net import Network,loss
from iter32_lift import lift
from iter32_grid import agreement
import iter16_kernel as k

OUT=SCREEN.parent/'learned_material'
EPOCHS=5
BATCH=12


def state(phase,**fields):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),**fields,
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def protocol():
    names=['iter32_net','iter32_lift','iter32_fit','test_iter32_net','iter16_kernel',
           'iter14_rank','iter32_screen','iter32_grid','iter27_planes']
    return dict(source=digest(SCREEN/'protocol.json'),pairs=digest(PAIRS/'report.json'),seed=42,epochs=EPOCHS,
        batch=BATCH,base=digest(k.OUT/'report.json'),files={n+'.py':digest(Path(n+'.py')) for n in names},
        scope='Training-library only. No weight or policy change for the independent validation or formal test.',
        estimator='CPU AdamW 0.003, cosine to 0.0003, 5 epochs, no model selection. Reserve 384 non-query parts to assess camera permutation.',
        gate='Real geometry screen first. Soft overlap gain over wrong camera order >=.05 with positive lower95. Then held 2000 and stable 1982 must each beat kernel by >=.005 with positive lower95, and beat camera control.',
        rank='Least squares nonnegative mix of kernel scores and predicted material IoU, centered within 7985 fitting triples. Same mix for wrong-camera control. Missing CAD grid keeps kernel.')


def fit(photos,grids,ids):
    model=Network()
    torch.set_num_threads(8)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    batches=(len(ids)+BATCH-1)//BATCH
    epochs_steps=EPOCHS*batches
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs_steps,eta_min=.0003)
    rng=np.random.default_rng(42)
    curve=[]
    for ep in range(EPOCHS):
        model.train()
        idx=rng.permutation(ids)
        total=0.
        for off in range(0,len(idx),BATCH):
            group=idx[off:off+BATCH]
            labels=torch.from_numpy(grids[group]).float()/255
            opt.zero_grad(set_to_none=True)
            pred=model(lift(photos[group]))
            err=loss(pred,labels)
            assert torch.isfinite(err)
            err.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sch.step()
            total+=float(err.detach())*len(group)
            if off%(BATCH*50)==0:state('training',epoch=ep+1,step=sch.last_epoch,steps=epochs_steps,n=off+len(group),loss=total/(off+len(group)))
        curve.append(total/len(idx))
    assert sch.last_epoch==epochs_steps
    return model.eval(),curve


@torch.inference_mode()
def estimate(net,photos,ids,grids,pairs=None):
    scores=[]
    for start in range(0,len(ids),BATCH):
        idx=ids[start:start+BATCH]
        result=[]
        for swapped in (False,True):
            p=net(lift(photos[idx],permuted=swapped)).sigmoid().numpy()*255
            assert np.isfinite(p).all()
            b=grids[idx,None] if pairs is None else grids[pairs[start:start+BATCH,1:]]
            result.append(agreement(p,b))
        scores.append(np.stack(result,axis=1))
        if pairs is not None and start%600==0:state('infer',n=start)
    return np.concatenate(scores)


def baseline(images,pairs,g):
    r=read(k.OUT/'report.json')
    p=read(k.OUT/'predictions.json')
    assert r['passed'] and r['predictions']==digest(k.OUT/'predictions.json') and r['ranking']['seal']==digest(k.OUT/'sealed.json')
    assert p['queries']==pairs[:,0].tolist()
    v,a=k.rank.extract(images,pairs)
    x=k.rank.design(v,g,a,'matched')
    cues=k.old.extra_features(images,pairs,g,np.zeros(len(images)))
    _,_,model=k.source()
    scores=k.apply_candidate(x,g,cues,np.array(p['new']),model)
    assert scores[NFIT:].argmax(1).tolist()==read(k.OUT/'sealed.json')['new']
    return scores


def blend(base,pred,y,good,mask):
    use=mask[:NFIT]&good
    assert use.sum()>7500
    def center(x):return x-x.mean(1,keepdims=True)
    diff=center((pred[:NFIT,0]-base[:NFIT])[use])
    gap=center((y-base[:NFIT])[use])
    weight=float(np.clip(np.sum(diff*gap)/np.sum(diff*diff),0.,1.))
    fused=np.where(mask[:,None,None],(1-weight)*base[:,None,:]+weight*pred,base[:,None,:])
    assert np.isfinite(fused).all()
    choices=dict(kernel=base.argmax(1),ordered=fused[:,0].argmax(1),shuffled=fused[:,1].argmax(1))
    return weight,{a:v[NFIT:].tolist() for a,v in choices.items()}


def assess():
    sealed=read(OUT/'sealed.json')
    assert sealed['protocol']==digest(OUT/'protocol.json') and sealed['weights']==digest(OUT/'network.pt')
    assert read(PAIRS/'report.json')['labels']==digest(PAIRS/'labels.json')
    rows=read(PAIRS/'labels.json')[NFIT:]
    assert [v['i'] for v in rows]==sealed['queries'] and len(rows)==2000
    data=np.asarray([v['scores'] for v in rows])
    stable=data[:,:,1].max(1)<=.005*read(PAIRS/'protocol.json')['pose_grid']**2
    assert stable.sum()==1982
    results={k:data[np.arange(len(rows)),v,0] for k,v in sealed['choices'].items()}
    assert abs(results['kernel'].mean()-.66580)<1.e-5
    def metrics(m):
        real=summary(results['kernel'][m],results['ordered'][m])
        control=summary(results['kernel'][m],results['shuffled'][m])
        return dict(ordered=real,shuffled=control,passed=bool(real['delta']>=.005 and real['ci95'][0]>0 and real['new']>control['new']))
    return dict(all=metrics(np.ones(len(rows),bool)),stable=metrics(stable),weight=sealed['weight'],seal=digest(OUT/'sealed.json'))


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    pin(OUT/'protocol.json',protocol())
    state('await_screen')
    with (SCREEN/'lock').open('r') as handle:
        fcntl.flock(handle,fcntl.LOCK_SH)
        r=read(SCREEN/'report.json')
    assert r['status']=='completed' and r['protocol']==digest(SCREEN/'protocol.json')
    assert all(digest(Path(n))==h for n,h in read(SCREEN/'protocol.json')['files'].items())
    common=dict(status='completed',protocol=digest(OUT/'protocol.json'),screen=digest(SCREEN/'report.json'))
    if not r['passed']:
        pin(OUT/'report.json',dict(**common,passed=False,stop='real_material_screen'))
        return
    state('inputs')
    from test_iter32_net import check
    import iter32_lift
    check()
    iter32_lift.check()
    torch.manual_seed(42)
    assert digest(GRIDS)==r['grid']['grid']
    grids=np.load(GRIDS,mmap_mode='r',allow_pickle=False)
    _,images,pairs,_,ids,g,good,y=inputs()
    photos=torch.from_numpy(images)
    present=grids.reshape(len(grids),-1).any(1)
    assert not present[pairs[NFIT:,0]].any()
    draw=np.random.default_rng(42).permutation(ids[present[ids]])
    aux,train=draw[:384],draw[384:]
    assert not np.isin(draw,pairs[:,0]).any() and len(train)>8500 and len(set(draw))==len(draw)
    pin(OUT/'split.json',dict(train=train.tolist(),check=aux.tolist()))
    weights=OUT/'network.pt'
    if not (OUT/'fit.json').is_file():
        net,curve=fit(photos,grids,train)
        tmp=weights.with_suffix('.partial')
        torch.save(net.state_dict(),tmp)
        tmp.replace(weights)
        pin(OUT/'fit.json',dict(train=len(train),check=len(aux),loss=curve,weights=digest(weights),
            split=digest(OUT/'split.json'),protocol=digest(OUT/'protocol.json')))
    trained=read(OUT/'fit.json')
    assert trained['weights']==digest(weights) and trained['protocol']==digest(OUT/'protocol.json')
    net=Network()
    net.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'))
    net.eval()
    state('camera_check')
    control=estimate(net,photos,aux,grids)[:,:,0]
    camera=summary(control[:,1],control[:,0])
    common.update(fit=trained,camera=camera)
    if camera['delta']<.05 or camera['ci95'][0]<=0:
        pin(OUT/'report.json',dict(**common,passed=False,stop='camera_check'))
        return
    pred=estimate(net,photos,pairs[:,0],grids,pairs)
    state('replay')
    base=baseline(images,pairs,g)
    mask=present[pairs[:,1:]].all(1)
    weight,choices=blend(base,pred,y,good,mask)
    pin(OUT/'sealed.json',dict(queries=pairs[NFIT:,0].tolist(),choices=choices,weight=weight,coverage=int(mask[NFIT:].sum()),
        protocol=digest(OUT/'protocol.json'),weights=trained['weights']))
    result=assess()
    ok=result['all']['passed'] and result['stable']['passed']
    pin(OUT/'report.json',dict(**common,passed=ok,ranking=result))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                state('completed')
            except Exception:
                state('attention_required')
                raise

"""CPU-only local similarity trial. No validation or test input."""
import fcntl,os,time
from pathlib import Path
import numpy as np
import torch
from bench_manifest import read,publish,digest
from iter2_joint import pin
import iter21_local as net
from iter21_assess import assess,OUT,PREV,PAIRS,NFIT
import iter16_kernel as v16

NAMES=('local','shuffled')


def state(phase,**details):
    publish(OUT/'state.json',dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],
            phase=phase,at=time.time(),**details))


def protocol():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and NFIT==8192
    assert digest(PREV/'report.json')=='80d1d18e7f6cf7204c0818bcbf3e5835c6e27f280d00c495d4368ef6be408afd'
    prev=read(PREV/'report.json')
    assert digest(PREV/'sealed.json')==prev['seal'] and digest(PREV/'protocol.json')==prev['protocol']
    scripts=['iter21_local','test_iter21_local','iter21_assess','iter21_train','iter19_rank','iter5_pairs','iter9_selective']
    h={p+'.py':digest(Path(p+'.py')) for p in scripts}
    for p,d in read(PREV/'protocol.json')['scripts'].items():
        assert digest(Path(p+'.py'))==d
        h[p+'.py']=d
    return dict(previous=digest(PREV/'report.json'),pairs=digest(PAIRS/'report.json'),scripts=h,
        epochs=net.EPOCHS,batch=net.BATCH,seed=net.SEED,torch=str(torch.__version__),cpu_threads=6,
        nfit=7985,nheld=2000,source='Only historical training triples. Same 7 candidate geometry properties in both CNNs.',
        primary='Equal average of kernel and local scores, argmax among all three. No fitting of mixing weights.',
        negative='Same-input and label pixel-permuted model, identical fixed permutation for each side, channel and view. Mix 1:1 with kernel.',
        gate='Gain >=.005 and paired lower95 positive over kernel and squared, above control. Required on all and stable, no subset tuning.',
        following='If passed, test fixed ranking on retrieved Dev-Mine 200. Require >=.010 over kernel, paired lower95>0, no Raw/Scale/validity loss, no timeouts. No test trigger.')


def kernel(images,pairs,g):
    prior=read(v16.OUT/'report.json')
    assert prior['passed'] and prior['predictions']==digest(v16.OUT/'predictions.json')
    p=read(v16.OUT/'predictions.json')
    assert p['queries'][NFIT:]==pairs[:,0].tolist()
    selected,b=np.unique(pairs,return_inverse=True)
    x=images[selected]
    b=b.reshape(-1,4)
    z=np.zeros(len(x))
    z[b[:,0]]=p['new'][NFIT:]
    vis,a=v16.rank.extract(x,b)
    inputs=v16.rank.design(vis,g,a,'matched')
    cues=v16.old.extra_features(x,b,g,z)
    _,_,model=v16.source()
    return v16.rank.base.predict(v16.old.augment(inputs,cues,'both'),model)


def run():
    state('preflight')
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    pin(OUT/'protocol.json',protocol())
    if not (OUT/'sealed.json').is_file():
        state('inputs')
        _,images,pairs,_,_,g,good,y=v16.old.inputs()
        old=read(PREV/'sealed.json')
        assert good.sum()==7985 and pairs[NFIT:,0].tolist()==old['queries']
        assert not set(pairs[:NFIT].ravel()).intersection(old['queries'])
        assert np.isfinite(y[good]).all() and np.isfinite(g).all()
        photos=torch.from_numpy(images)
        train=torch.from_numpy(pairs[:NFIT][good])
        features=torch.from_numpy(g[:NFIT][good]).float()
        labels=torch.from_numpy(y[good]).float()
        held=torch.from_numpy(pairs[NFIT:])
        heldg=torch.from_numpy(g[NFIT:]).float()
        weights={}
        predictions={}
        for name in NAMES:
            path=OUT/(name+'.safetensors')
            if not path.exists():
                def progress(epoch,step,loss):state(name,epoch=epoch,n=step,loss=loss)
                model=net.fit(photos,train,features,labels,name=='shuffled',progress)
                net.store(model,path)
            weights[path.name]=digest(path)
            state('predict_'+name)
            model=net.load(path)
            predictions[name]=net.predict(model,photos,held,heldg)
        state('replay_kernel')
        ref=kernel(images,pairs[NFIT:],g[NFIT:])
        assert ref.argmax(1).tolist()==old['choices']['kernel'] and np.isfinite(ref).all()
        predictions.update(fused=(ref+predictions['local'])/2,control=(ref+predictions['shuffled'])/2)
        choices={k:v.argmax(1).tolist() for k,v in predictions.items()}
        choices.update({k:old['choices'][k] for k in ('kernel','squared')})
        assert read(OUT/'protocol.json')==protocol()
        pin(OUT/'sealed.json',dict(choices=choices,queries=old['queries'],weights=weights,protocol=digest(OUT/'protocol.json')))
    state('assess')
    result=assess()
    state('completed',passed=result['passed'],report=digest(OUT/'report.json'))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    os.umask(0o077)
    os.nice(13)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:run()
            except Exception as exc:
                state('attention_required',error_type=type(exc).__name__)
                raise

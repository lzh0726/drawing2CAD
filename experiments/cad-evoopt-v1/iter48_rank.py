"""Does the fixed round-44 auxiliary model improve selection among the same CAD triples?"""
import fcntl,os,time
from pathlib import Path
import numpy as np
import torch
from iter44_train import OUT as TRAIN,F,D,NEW,train,read,pin,digest,publish

OUT=F.parent/'partial_rank'


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),n=n,
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def check_source():
    trained=read(TRAIN/'report.json')
    cfg=read(TRAIN/'protocol.json')
    old=read(F/'report.json')
    assert trained['passed'] and trained['fit']['protocol']==trained['protocol']==digest(TRAIN/'protocol.json')
    assert cfg['script']==digest(Path('iter44_train.py')) and cfg['loss']==digest(Path('iter44_loss.py'))
    assert trained['fit']['weights']==digest(TRAIN/'network.pt')
    assert cfg['baseline']==digest(F/'report.json') and cfg['split']==digest(F/'split.json')
    assert old['protocol']==digest(F/'protocol.json') and old['screen']==digest(D/'report.json')
    assert all(digest(Path(k))==h for k,h in read(F/'protocol.json')['files'].items())
    assert old['ranking']['seal']==digest(F/'sealed.json')
    assert digest(NEW)==read(D/'report.json')['grid']['grid']
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),source=digest(TRAIN/'report.json'),
        earlier=digest(F/'report.json'),queries=2000,stable=1982,
        intervention='Round 44 occupancy scores with round 36 blend fit on original fitting triples. Paired camera scramble, old model and frozen kernel.',
        gate='Both all and stable gain >=.005 over kernel, positive paired lower95 over kernel and old model, above scrambled. No automatic promotion.'))


def choose():
    _,images,pairs,_,_,g,good,y=train.inputs()
    s=read(F/'split.json')
    assert not np.isin(s['train']+s['check'],pairs[:,0]).any()
    grid=np.load(NEW,mmap_mode='r',allow_pickle=False)
    valid=grid.reshape(len(grid),-1).any(1)
    cut=train.NFIT
    assert len(pairs)==cut+2000 and not valid[pairs[cut:,0]].any()
    mask=valid[pairs[:,1:]].all(1)
    net=train.Network()
    net.load_state_dict(torch.load(TRAIN/'network.pt',map_location='cpu',weights_only=True))
    train.state=state
    pred=train.estimate(net.eval(),torch.from_numpy(images),pairs[:,0],grid,pairs)
    state('blend')
    base=train.baseline(images,pairs,g)
    w,picks=train.blend(base,pred,y,good,mask)
    previous=read(F/'sealed.json')
    assert previous['queries']==pairs[cut:,0].tolist() and previous['choices']['kernel']==picks['kernel']
    picks['old_model']=previous['choices']['ordered']
    assert all(np.array_equal(np.asarray(v)[~mask[cut:]],np.asarray(picks['kernel'])[~mask[cut:]]) for v in picks.values())
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),queries=previous['queries'],
        choices=picks,coverage=int(mask[cut:].sum()),weight=w))


def assess():
    seal=read(OUT/'sealed.json')
    assert seal['protocol']==digest(OUT/'protocol.json')
    assert digest(train.PAIRS/'labels.json')==read(train.PAIRS/'report.json')['labels']
    rows=read(train.PAIRS/'labels.json')[train.NFIT:]
    assert [r['i'] for r in rows]==seal['queries'] and len(rows)==2000
    data=np.asarray([r['scores'] for r in rows])
    clean=data[:,:,1].max(1)<=.005*read(train.PAIRS/'protocol.json')['pose_grid']**2
    assert clean.sum()==1982
    val={k:data[np.arange(len(rows)),v,0] for k,v in seal['choices'].items()}
    def stats(key,m):
        res={k:train.summary(val['kernel'][m],v[m]) for k,v in val.items() if k!='kernel'}
        assert res['old_model']==read(F/'report.json')['ranking'][key]['ordered']
        res['versus_old']=train.summary(val['old_model'][m],val['ordered'][m])
        a=res['ordered']
        res['passed']=bool(a['delta']>=.005 and a['ci95'][0]>0 and a['new']>res['shuffled']['new']
            and res['versus_old']['ci95'][0]>0)
        return res
    full=stats('all',np.ones(2000,bool))
    stable=stats('stable',clean)
    pin(OUT/'report.json',dict(status='completed',protocol=seal['protocol'],seal=digest(OUT/'sealed.json'),
        passed=full['passed'] and stable['passed'],all=full,stable=stable,weight=seal['weight'],coverage=seal['coverage']))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    os.umask(0o077)
    os.nice(14)
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('verify')
                check_source()
                if not (OUT/'sealed.json').exists():choose()
                assess()
                state('completed',2000)
            except Exception:
                state('attention_required')
                raise

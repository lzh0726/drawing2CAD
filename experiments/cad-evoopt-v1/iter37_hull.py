"""Diagnostic controls only. Same 384 parts, then blind replay on existing gallery triples."""
import os,time,fcntl
from pathlib import Path
import numpy as np
import torch
from bench_manifest import digest,read,publish
from iter2_joint import pin
from iter14_hull import OPPOSITE
from iter14_rank import features,summary,PAIRS,NFIT
from iter32_lift import lift
from iter32_grid import agreement
from iter32_net import Network
from iter36_confirm import LEARN as F,NEW,OUT as D

OUT=F.parent/'material_controls'


def state(phase):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def hull(x):
    # lift already puts opposite views in the same world coordinates.
    masks=x[:,::3]
    return (.5*(masks[:,:4]+masks[:,OPPOSITE])).amin(1)


def test():
    x=torch.zeros((2,24,2,2,2))
    x[:,::3]=1
    x[1,3*OPPOSITE[0],0,0,0]=0
    x[1,3,1,0,0]=x[1,3*OPPOSITE[1],1,0,0]=0
    y=hull(x)
    assert y[0].sum()==8 and y[1,0,0,0]==.5 and y[1,1,0,0]==0 and y[1].sum()==6.5
    a=np.array([[[[255.,0]]]])
    b=np.array([[[[[255,0]]],[[[255,255]]],[[[0,255]]]]])
    np.testing.assert_allclose(agreement(a,b),[[1,.5,0]])


@torch.inference_mode()
def measure(photos,ids,grids,model=None,peers=None):
    values=[]
    for i in range(0,len(ids),12):
        idx=ids[i:i+12]
        ref=grids[idx,None] if peers is None else grids[peers[i:i+12]]
        rows=[]
        for permuted in [False,True]:
            x=lift(photos[idx],permuted=permuted)
            est=hull(x) if model is None else model(x).sigmoid()
            pred=est.numpy()*255
            score=agreement(pred,ref)
            if peers is None:
                dif=pred-ref[:,0]
                def fraction(v):return v.clip(min=0).sum((1,2,3))/ref[:,0].sum((1,2,3))
                score=np.column_stack([score,fraction(dif),fraction(-dif)])
            rows.append(score)
        values.append(np.stack(rows,axis=1))
    a=np.concatenate(values)
    assert np.isfinite(a).all()
    return a


def describe(a):
    return dict(camera=summary(a[:,1,0],a[:,0,0]),median_excess=float(np.median(a[:,0,1])),
        median_missing=float(np.median(a[:,0,2])))


def compare(photos,pairs,grids,net,r):
    assert digest(F/'sealed.json')==r['ranking']['seal']
    s=read(F/'sealed.json')
    ids,peers=pairs[:,0],pairs[:,1:]
    assert ids.tolist()==s['queries'] and len(ids)==2000 and not grids[ids].any()
    ok=grids[peers].reshape(len(ids),3,-1).any(2).all(1)
    assert ok.sum()==s['coverage']
    choices={'kernel':s['choices']['kernel'],'fused':s['choices']['ordered']}
    for key,model in [('hull',None),('net',net)]:
        scores=measure(photos,ids,grids,model,peers)
        for j in range(2):
            choices[key+('_swapped' if j else '')]=np.where(ok,scores[:,j].argmax(1),choices['kernel']).tolist()
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),source=digest(F/'sealed.json'),
        queries=ids.tolist(),choices=choices,coverage=int(ok.sum())))
    assert digest(PAIRS/'labels.json')==read(PAIRS/'report.json')['labels']
    rows=read(PAIRS/'labels.json')[NFIT:]
    assert [a['i'] for a in rows]==ids.tolist()
    data=np.array([a['scores'] for a in rows])
    stable=data[:,:,1].max(1)<=.005*read(PAIRS/'protocol.json')['pose_grid']**2
    assert stable.sum()==1982
    vals={k:data[np.arange(len(ids)),v,0] for k,v in choices.items()}
    def group(mask,key):
        out={k:summary(vals['kernel'][mask],v[mask]) for k,v in vals.items() if k!='kernel'}
        assert out['fused']==r['ranking'][key]['ordered']
        out['net_over_hull']=summary(vals['hull'][mask],vals['net'][mask])
        return out
    return dict(coverage=int(ok.sum()),all=group(np.ones(len(ids),bool),'all'),stable=group(stable,'stable'),
        seal=digest(OUT/'sealed.json'))


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    test()
    state('verify')
    assert digest(F/'protocol.json')=='c47949a618b27e67639aa8eed152d3705c4fd3b588952d4c66bb92ac697cb293'
    assert digest(F/'split.json')=='3244c2818c01e429c34d1ca72a2b126f2955e6973609d926f5c0a54336aae8ed'
    assert read(D/'report.json')['passed'] and digest(NEW)==read(D/'report.json')['grid']['grid']
    a=read(F/'protocol.json')
    assert a['pairs']==digest(PAIRS/'report.json') and read(PAIRS/'report.json')['neighbors']==digest(PAIRS/'neighbors.json')
    assert all(digest(Path(n))==v for n,v in a['files'].items())
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),split=digest(F/'split.json'),fit=digest(F/'protocol.json'),
        screen=digest(D/'report.json'),hull=digest(Path('iter14_hull.py')),
        hypothesis='384 nonquery parts. Network beats soft hull by >=.05 mean grid overlap with lower95>0. Measure excess and missing fractions relative to part mass.',
        secondary='If round 36 reached ranking, replay pure net and hull, correct and permuted. Original ranker on incomplete triples. No promotion or tuning.'))
    pairs=np.asarray(read(PAIRS/'neighbors.json'))
    split=read(F/'split.json')
    ids=np.asarray(split['check'])
    assert len(set(ids))==len(ids)==384 and not np.isin(ids,split['train']).any()
    assert not np.isin(split['train']+split['check'],pairs[:,0]).any()
    grids=np.load(NEW,mmap_mode='r',allow_pickle=False)
    assert grids[ids].reshape(len(ids),-1).any(1).all()
    photos=torch.from_numpy(features())
    state('hull')
    h=measure(photos,ids,grids)
    pin(OUT/'hull.json',describe(h))
    state('await_fit')
    with (F/'lock').open('r') as f:fcntl.flock(f,fcntl.LOCK_SH)
    r=read(F/'report.json')
    assert r['status']=='completed' and r['protocol']==digest(F/'protocol.json') and r['screen']==digest(D/'report.json')
    assert r['fit']==read(F/'fit.json') and r['fit']['split']==digest(F/'split.json') and r['fit']['weights']==digest(F/'network.pt')
    net=Network()
    net.load_state_dict(torch.load(F/'network.pt',weights_only=True,map_location='cpu'))
    net.eval()
    state('camera')
    m=measure(photos,ids,grids,net)
    for k in ('old','new'):
        assert np.isclose(describe(m)['camera'][k],r['camera'][k],atol=1.e-6,rtol=0)
    delta=summary(h[:,0,0],m[:,0,0])
    result=dict(status='completed',protocol=digest(OUT/'protocol.json'),source=digest(F/'report.json'),
        direct=describe(h),learned=describe(m),paired=delta,supported=bool(delta['delta']>=.05 and delta['ci95'][0]>0))
    if 'ranking' in r:
        state('pairs')
        result['retrieval']=compare(photos,pairs[NFIT:],grids,net,r)
    pin(OUT/'report.json',result)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(14)
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as file:
        fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                state('completed')
            except Exception:
                state('attention_required')
                raise

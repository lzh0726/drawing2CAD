"""Does the pre-registered half calibration help choose a CAD program? Training library only."""
import fcntl,os,time
from pathlib import Path
import numpy as np
import torch
import iter32_fit as fit
import iter41_half as cal
from iter36_confirm import LEARN as F,NEW,OUT as D
from bench_manifest import read,digest,publish
from iter2_joint import pin

OUT=F.parent/'calibrated_rank'


def state(phase,n=0):
    publish(OUT/'state.json',dict(pid=os.getpid(),phase=phase,n=n,at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


@torch.inference_mode()
def estimate(model,photos,pairs,grids,t):
    raw=[]
    corrected=[]
    for i in range(0,len(pairs),fit.BATCH):
        if i%600==0:state('infer',i)
        p=pairs[i:i+fit.BATCH]
        ref=grids[p[:,1:]]
        x=photos[p[:,0]]
        row=[]
        for swapped in (False,True):
            q=model(fit.lift(x,permuted=swapped)).sigmoid().numpy()*255
            row.append([fit.agreement(q,ref),fit.agreement(cal.correct(q,t),ref)])
        a,b=np.asarray(row).transpose(1,2,0,3)
        raw.append(a)
        corrected.append(b)
    return np.concatenate(raw),np.concatenate(corrected)


def assess():
    s=read(OUT/'sealed.json')
    assert digest(OUT/'protocol.json')==s['protocol']
    assert digest(fit.PAIRS/'labels.json')==read(fit.PAIRS/'report.json')['labels']
    rows=read(fit.PAIRS/'labels.json')[fit.NFIT:]
    assert [r['i'] for r in rows]==s['queries'] and len(rows)==2000
    data=np.array([r['scores'] for r in rows])
    clean=data[:,:,1].max(1)<=.005*read(fit.PAIRS/'protocol.json')['pose_grid']**2
    assert clean.sum()==1982
    outcomes={k:data[np.arange(len(rows)),v,0] for k,v in s['choices'].items()}
    previous=read(F/'report.json')
    def stats(key,m):
        ref=outcomes['kernel'][m]
        result={k:fit.summary(ref,v[m]) for k,v in outcomes.items() if k!='kernel'}
        assert result['original']==previous['ranking'][key]['ordered']
        result['calibration_effect']=fit.summary(outcomes['original'][m],outcomes['ordered'][m])
        a=result['ordered']
        result['passed']=bool(a['delta']>=.005 and a['ci95'][0]>0 and a['new']>result['shuffled']['new']
                              and result['calibration_effect']['ci95'][0]>0)
        return result
    full=stats('all',np.ones(len(rows),bool))
    subset=stats('stable',clean)
    pin(OUT/'report.json',dict(status='completed',passed=full['passed'] and subset['passed'],
        all=full,stable=subset,weight=s['weight'],original_weight=s['original_weight'],
        coverage=s['coverage'],protocol=s['protocol'],seal=digest(OUT/'sealed.json')))


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    state('preflight')
    c=read(cal.OUT/'report.json')
    assert c['passed'] and c['protocol']==digest(cal.OUT/'protocol.json')
    assert read(cal.OUT/'protocol.json')['script']==digest(Path('iter41_half.py'))
    assert digest(Path('iter40_calibrate.py'))==read(cal.c.OUT/'protocol.json')['script']
    assert c['table']==digest(cal.OUT/'table.json')
    lut=read(cal.OUT/'table.json')
    assert lut['split']==digest(F/'split.json')
    t=np.array(lut['values'])
    assert t.shape==(256,) and np.all(np.diff(t)>=0) and 0<=t[0]<=t[-1]<=255
    state('await_original')
    with (F/'lock').open('r') as f:fcntl.flock(f,fcntl.LOCK_SH)
    r=read(F/'report.json')
    seal=read(F/'sealed.json')
    assert r['status']=='completed' and r['protocol']==digest(F/'protocol.json')==seal['protocol']
    assert r['screen']==digest(D/'report.json') and r['fit']['split']==lut['split']
    assert digest(NEW)==read(D/'report.json')['grid']['grid']
    assert r['ranking']['seal']==digest(F/'sealed.json') and r['fit']['weights']==digest(F/'network.pt')
    assert all(digest(Path(k))==v for k,v in read(F/'protocol.json')['files'].items())
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),source=digest(F/'report.json'),
        calibration=digest(cal.OUT/'report.json'),queries=2000,stable=1982,seed=42,
        design='Only half calibration, use round 36 blend re-estimated on original fitting queries. Replay uncalibrated. Secondary ablation keeps old mixing weight.',
        gate='Both splits gain >=.005 lower95>0 over kernel, above shuffled. Paired lower95>0 against uncalibrated blend. No automatic release.'))
    if (OUT/'sealed.json').exists():return assess()
    state('inputs')
    _,images,pairs,_,_,g,good,y=fit.inputs()
    s=read(F/'split.json')
    assert not np.isin(s['train']+s['check'],pairs[:,0]).any()
    grid=np.load(NEW,mmap_mode='r',allow_pickle=False)
    valid=grid.reshape(len(grid),-1).any(1)
    assert not valid[pairs[fit.NFIT:,0]].any()
    mask=valid[pairs[:,1:]].all(1)
    net=fit.Network()
    net.load_state_dict(torch.load(F/'network.pt',map_location='cpu',weights_only=True))
    raw,corrected=estimate(net.eval(),torch.from_numpy(images),pairs,grid,t)
    state('replay')
    base=fit.baseline(images,pairs,g)
    w0,old=fit.blend(base,raw,y,good,mask)
    assert old==seal['choices'] and abs(w0-seal['weight'])<1.e-7
    w,picks=fit.blend(base,corrected,y,good,mask)
    picks['original']=old['ordered']
    same=np.where(mask[:,None],(1-w0)*base+w0*corrected[:,0],base)
    picks['same_weight']=same[fit.NFIT:].argmax(1).tolist()
    assert all(np.array_equal(np.asarray(v)[~mask[fit.NFIT:]],np.asarray(picks['kernel'])[~mask[fit.NFIT:]]) for v in picks.values())
    pin(OUT/'sealed.json',dict(queries=pairs[fit.NFIT:,0].tolist(),choices=picks,weight=w,original_weight=w0,
        protocol=digest(OUT/'protocol.json'),coverage=int(mask[fit.NFIT:].sum())))
    assess()


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(14)
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                state('completed',2000)
            except Exception:
                state('attention_required')
                raise

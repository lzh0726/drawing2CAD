"""Apply the pre-registered local fusion once to the original Dev-Mine triples."""
import fcntl,os
from pathlib import Path
import numpy as np
import torch
from bench_manifest import SIM,read,digest,lines
from iter2_joint import BASE,FIELDS,NORM,RAW,SCALE,pin,sha
from iter14_transfer import data,training_code,SRC,BANK,prev,fit
from iter9_selective import summary
import iter16_transfer as old
import iter21_assess as screen
import iter21_train as train
import iter21_local as net

OUT=old.I/'local_patch_mine'
PRIOR=old.OUT/'mine'
TRAIN=screen.OUT


def qualified():
    if not (TRAIN/'report.json').is_file():return False
    r=read(TRAIN/'report.json')
    state=read(TRAIN/'state.json')
    if state['phase']!='completed' or not state['passed'] or not r['passed']:return False
    assert state['report']==digest(TRAIN/'report.json')
    assert digest(TRAIN/'protocol.json')=='32858412f697ccd06d8bb3b0f58a3f726097b0ab4186543f86a692adaacb1a36'
    assert read(TRAIN/'protocol.json')==train.protocol()
    seal,cfg,_,upper,pred,clean,_=screen.load()
    assert r['seal']==seal and r['protocol']==cfg
    assert set(read(TRAIN/'sealed.json')['weights'])=={'local.safetensors','shuffled.safetensors'}
    for name,mask in [('all',np.ones(2000,bool)),('clean',clean)]:
        group=screen.describe(upper,pred,mask)
        delta=group['comparisons']
        if not all(delta[k]['delta']>=.005 and delta[k]['ci95'][0]>0 for k in ('kernel','squared')):return False
        if not delta['control']['delta']>0 or r[name]!=dict(group,passed=True):return False
    return True


def select():
    assert digest(PRIOR/'report.json')=='b1f6120e0f33213e65cc29bfcf68ef1225dee6c8d6cdc4b15434a6390136e6ca'
    assert digest(SRC/'report.json')=='80c6d75cd0e1928a3fd2cccb8b39600336882a46b8fcf124f6446e338b23491e'
    prior=read(PRIOR/'report.json')
    assert prior['seal']==digest(PRIOR/'sealed.json') and prior['protocol']==digest(old.OUT/'protocol.json')
    cfg=read(old.OUT/'protocol.json')
    assert cfg['script']==digest(Path('iter16_transfer.py')) and cfg['scoring']==digest(Path('iter14_transfer.py'))
    assert cfg['fit']==digest(old.k.OUT/'report.json')
    assert read(SRC/'report.json')['seal']==digest(SRC/'sealed.json')
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),training=digest(TRAIN/'report.json'),
        prior=digest(PRIOR/'report.json'),source=digest(SRC/'report.json'),admission=digest(SRC/'admitted.json'),
        choice='Mean of unmodified local and kernel scores over original valid candidates, first on ties.',
        gate=read(TRAIN/'protocol.json')['following'],seed=42,resamples=10000))
    ids,peers,images=data(SRC)
    assert images.shape==(800,3,8192) and images.dtype==np.uint8
    assert digest(BANK/'retrieved.json')==read(BANK/'report.json')['retrieved']
    geo=read(BANK/'retrieved.json')
    _,median=prev.models()
    g=np.array([[geo[t['id']] or median for t in peers[i]] for i in ids])
    params,model,weights,bank=old.load()
    a=np.arange(800).reshape(-1,4)
    vis,agree=fit.rank.extract(images,a)
    x=fit.rank.design(vis,g,agree,'matched')
    cues=fit.extra_features(images,a,g,fit.volume.predict(images,params))
    z=old.k.forecast(old.k.design(images[a[:,0]],params),bank,weights)
    kernel=old.k.apply_candidate(x,g,cues,z,model)
    scores=dict(kernel=kernel)
    for name in ('local','shuffled'):
        m=net.load(TRAIN/(name+'.safetensors'))
        scores[name]=net.predict(m,torch.from_numpy(images),torch.from_numpy(a),torch.from_numpy(g).float())
    scores.update(fused=(kernel+scores['local'])/2,control=(kernel+scores['shuffled'])/2)
    hashes={r['id']:r['sha'] for r in read(SRC/'sealed.json')}
    legacy=read(PRIOR/'sealed.json')
    assert hashes.keys()==legacy.keys()==set(ids)
    picks={}
    usable=0
    for j,i in enumerate(ids):
        f=SRC/'blind'/(i+'.json')
        assert digest(f)==hashes[i]
        row=read(f)
        assert row['id']==i and len(row['candidates'])==3
        assert all(q['sha']==sha(training_code(p)) for q,p in zip(row['candidates'],peers[i]))
        valid=[t for t,q in enumerate(row['candidates']) if q['ok']]
        usable+=len(valid)
        picks[i]={k:max(valid,key=lambda t:v[j,t]) for k,v in scores.items()}
        assert picks[i]['kernel']==legacy[i]['after']
    assert usable==593 and len(picks)==200
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),choices=picks))


def evaluate():
    lock=read(OUT/'sealed.json')
    assert lock['protocol']==digest(OUT/'protocol.json')
    prior=read(PRIOR/'report.json')
    fp=read(BASE/'metrics/C.json')['scoring_implementation']
    assert fp==prior['scoring']==read(SRC/'report.json')['scoring'] and prior['timeouts']==0
    assert digest(PRIOR/'paired.json')==prior['pairs']
    before=read(PRIOR/'paired.json')
    peers=read(SRC/'admitted.json')['neighbors']
    refs={q['id']:q['step_sha256'] for q in lines(SIM/'phase1_cases.jsonl') if q['split']=='dev_mine'}
    assert len(refs)==200 and refs.keys()==lock['choices'].keys()==before.keys()==peers.keys()
    paired={}
    for i,choices in lock['choices'].items():
        def cached(j):
            code=training_code(peers[i][j])
            r=read(SRC/'scores'/(sha(refs[i]+fp+code)+'.json'))
            assert not r['timeout'] and all(0<=r[k]<=1.000001 for k in FIELDS)
            return {k:r[k] for k in FIELDS}
        paired[i]={k:cached(j) for k,j in choices.items()}
        assert paired[i]['kernel']==before[i]['after']
    pin(OUT/'paired.json',paired)
    def values(arm,k):return np.array([paired[i][arm][k] for i in sorted(paired)],float)
    metrics={k:summary(values('kernel',k),values('fused',k)) for k in FIELDS}
    assert all(abs(v['old']-prior['metrics'][k]['new'])<1.e-9 for k,v in metrics.items())
    checks={k:summary(values(k,NORM),values('fused',NORM)) for k in ('control','local','shuffled')}
    passed=metrics[NORM]['delta']>=.010 and metrics[NORM]['ci95'][0]>0
    passed=passed and all(metrics[k]['delta']>=0 for k in (RAW,SCALE,'valid_single'))
    pin(OUT/'report.json',dict(n=200,usable=593,timeouts=0,scoring=fp,metrics=metrics,vs=checks,passed=passed,
        changed=sum(q['kernel']!=q['fused'] for q in lock['choices'].values()),
        pairs=digest(OUT/'paired.json'),seal=digest(OUT/'sealed.json'),protocol=lock['protocol']))


if __name__=='__main__':
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU with assertions required')
    os.umask(0o077)
    os.nice(13)
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if not qualified():
        print('No completed passing training screen. No development predictions.')
        raise SystemExit(0)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            select()
            evaluate()

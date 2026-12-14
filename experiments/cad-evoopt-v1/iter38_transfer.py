"""Dev-Mine 200 only. Freeze volume-assisted picks before reading any OCCT outcomes."""
import os
from pathlib import Path
import numpy as np
from bench_manifest import RUN,SIM,digest,read,lines

I=RUN/'iteration2'
OUT=I/'volume_transfer_mine'
LEARN=I/'learned_material_v2'
SCREEN=I/'material_retest'
SRC=I/'spatial_mine200'
PRIOR=I/'kernel_transfer/mine'
ARMS=('kernel','ordered','shuffled')


def release():
    r=read(LEARN/'report.json')
    if r.get('passed') is not True:return None
    from iter36_confirm import NEW,retry
    from iter32_fit import PAIRS,NFIT
    lock=read(LEARN/'sealed.json')
    assert r['status']=='completed' and r['ranking']['seal']==digest(LEARN/'sealed.json')
    assert r['protocol']==lock['protocol']==digest(LEARN/'protocol.json')=='c47949a618b27e67639aa8eed152d3705c4fd3b588952d4c66bb92ac697cb293'
    assert r['fit']==read(LEARN/'fit.json') and r['fit']['protocol']==r['protocol']
    assert r['fit']['weights']==lock['weights']==digest(LEARN/'network.pt')
    assert r['fit']['split']==digest(LEARN/'split.json')
    assert r['ranking']['weight']==lock['weight'] and 0<lock['weight']<=1
    assert r['camera']['delta']>=.05 and r['camera']['ci95'][0]>0
    assert all(r['ranking'][a]['passed'] for a in ('all','stable'))
    check=read(SCREEN/'report.json')
    assert check['passed'] and check['coverage']>=.95 and digest(SCREEN/'report.json')==r['screen']
    cfg=read(LEARN/'protocol.json')
    assert cfg['source']==check['protocol']==digest(SCREEN/'protocol.json')
    assert digest(LEARN/'split.json')=='3244c2818c01e429c34d1ca72a2b126f2955e6973609d926f5c0a54336aae8ed'
    assert cfg['base']==digest(I/'kernel_volume/report.json') and cfg['pairs']==digest(PAIRS/'report.json')
    assert digest(retry.OUT/'report.json')==check['grid']['recovery'] and read(retry.OUT/'report.json')['passed']
    for folder in (LEARN,SCREEN,retry.OUT):
        assert all(digest(Path(f))==h for f,h in read(folder/'protocol.json')['files'].items())
    # Recheck masking without loading any query geometry or score table.
    assert digest(NEW)==check['grid']['grid'] and digest(PAIRS/'neighbors.json')==read(PAIRS/'report.json')['neighbors']
    grids=np.load(NEW,mmap_mode='r',allow_pickle=False)
    present=grids.reshape(len(grids),-1).any(1)
    p=np.asarray(read(PAIRS/'neighbors.json'))
    held=p[NFIT:]
    assert len(held)==2000 and held[:,0].tolist()==lock['queries'] and not present[held[:,0]].any()
    split=read(LEARN/'split.json')
    idx=split['train']+split['check']
    assert len(split['check'])==384 and len(set(idx))==len(idx)==r['fit']['train']+384
    assert present[idx].all() and not set(idx).intersection(p[:,0])
    mask=present[held[:,1:]].all(1)
    picks=lock['choices']
    assert mask.sum()==lock['coverage']
    assert all(np.array_equal(np.asarray(picks[name])[~mask],np.asarray(picks['kernel'])[~mask]) for name in ARMS[1:])
    return lock['weight']


def kernel(ids,peers,images):
    import iter16_transfer as old
    fit=old.fit
    params,model,weights,bank=old.load()
    assert digest(old.BANK/'retrieved.json')==read(old.BANK/'report.json')['retrieved']
    geo=read(old.BANK/'retrieved.json')
    median=read(fit.rank.OUT/'sealed.json')['median']
    assert digest(fit.rank.OUT/'sealed.json')==read(fit.rank.OUT/'report.json')['seal']
    g=np.array([[geo[t['id']] or median for t in peers[i]] for i in ids])
    a=np.arange(len(images)).reshape(-1,4)
    vis,agree=fit.rank.extract(images,a)
    x=fit.rank.design(vis,g,agree,'matched')
    cues=fit.extra_features(images,a,g,fit.volume.predict(images,params))
    estimate=old.k.forecast(old.k.design(images[a[:,0]],params),bank,weights)
    return old.k.apply_candidate(x,g,cues,estimate,model)


def materials(ids,peers,images):
    from iter36_retry import measured,retry,meshes,N
    # A neighbor reused by multiple queries has one STL and the same native camera masks.
    slots=[v for i in ids for v in peers[i]]
    first={}
    masks=images.reshape(len(ids),4,3,-1)[:,1:,0].reshape(len(slots),-1)
    for j,row in enumerate(slots):
        a=first.setdefault(row['id'],j)
        assert row['key']==slots[a]['key'] and np.array_equal(masks[a],masks[j])
    grids=np.zeros((len(slots),N,N,N),np.uint8)
    recovered=0
    for j,blob in meshes(slots,list(first.values())):
        rec=measured(blob,masks[j])
        if rec is not None and rec[0].any():grids[j]=rec[0]
        else:
            _,g=retry(blob,masks[j])
            if g is not None:
                grids[j]=g
                recovered+=1
    g=grids[[first[t['id']] for t in slots]].reshape(len(ids),3,N,N,N)
    return g,dict(distinct=len(first),retried_ok=recovered,missing_slots=int((~g.any((2,3,4))).sum()))


def infer(images,grids):
    import torch
    from iter32_net import Network
    from iter32_lift import lift
    from iter32_grid import agreement
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    net=Network()
    net.load_state_dict(torch.load(LEARN/'network.pt',weights_only=True,map_location='cpu'))
    net.eval()
    with torch.inference_mode():
        batches=[]
        for start in range(0,len(images),12):
            q=torch.from_numpy(images[start:start+12])
            pred=[net(lift(q,permuted=p)).sigmoid().numpy()*255 for p in (False,True)]
            batches.append(np.stack([agreement(x,grids[start:start+12]) for x in pred],axis=1))
    return np.concatenate(batches)


def choose(base,pred,weight,ok,complete):
    assert len(ok)>0 and np.isfinite(base).all()
    def pick(x):return max(ok,key=lambda k:x[k])
    picks=dict.fromkeys(ARMS,pick(base))
    if complete:
        fused=(1-weight)*base+weight*pred
        assert fused.shape==(2,3) and np.isfinite(fused).all()
        picks.update(ordered=pick(fused[0]),shuffled=pick(fused[1]))
    return picks


def select(cfg):
    from iter14_transfer import data
    from iter2_joint import pin
    ids,peers,images=data(SRC)
    prior=read(PRIOR/'sealed.json')
    hashes={r['id']:r['sha'] for r in read(SRC/'sealed.json')}
    assert len(ids)==200 and set(ids)==prior.keys()==hashes.keys()
    base=kernel(ids,peers,images)
    grids,info=materials(ids,peers,images)
    complete=grids.any((2,3,4)).all(1)
    pred=infer(images[::4],grids)
    rows={}
    for j,i in enumerate(ids):
        path=SRC/'blind'/(i+'.json')
        assert digest(path)==hashes[i]
        blind=read(path)
        assert blind['id']==i and blind['lock']==cfg['admitted'] and len(blind['candidates'])==3
        ok=[t for t,c in enumerate(blind['candidates']) if c['ok']]
        picks=choose(base[j],pred[j],cfg['weight'],ok,complete[j])
        assert picks['kernel']==prior[i]['after']
        rows[i]=dict(picks=picks,complete=bool(complete[j]),ok=ok)
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),rows=rows,grid=info))


def passed(primary,control,others,timeouts):
    return bool(primary['delta']>=.010 and primary['ci95'][0]>0 and primary['new']>control['new']
                and all(m['delta']>=0 for m in others) and timeouts==0)


def assess(cfg):
    from iter2_joint import pin,sha,NORM,RAW,SCALE
    from iter2_library import training_code
    from iter9_selective import summary
    seal=read(OUT/'sealed.json')
    assert seal['protocol']==digest(OUT/'protocol.json') and read(OUT/'protocol.json')==cfg
    r=read(SRC/'report.json')
    old=read(PRIOR/'report.json')
    fp=r['scoring']
    assert r['seal']==cfg['blind']==digest(SRC/'sealed.json') and r['split']=='dev_mine'
    assert old['seal']==cfg['kernel']==digest(PRIOR/'sealed.json') and old['scoring']==fp
    assert old['pairs']==digest(PRIOR/'paired.json') and old['protocol']==digest(PRIOR.parent/'protocol.json')
    assert cfg['admitted']==digest(SRC/'admitted.json') and digest(SIM/'phase1_cases.jsonl')==cfg['cases']
    peers=read(SRC/'admitted.json')['neighbors']
    refs={r['id']:r['step_sha256'] for r in lines(SIM/'phase1_cases.jsonl') if r['split']=='dev_mine'}
    history=read(PRIOR/'paired.json')
    assert len(refs)==200 and refs.keys()==history.keys()==seal['rows'].keys()
    fields=(NORM,SCALE,RAW,'valid_single')
    rows={}
    timeouts=0
    for item in read(SRC/'sealed.json'):
        i=item['id']
        path=SRC/'blind'/(i+'.json')
        assert digest(path)==item['sha']
        rec=read(path)['candidates']
        row=seal['rows'][i]
        scores={}
        for j in row['ok']:
            code=training_code(peers[i][j])
            assert rec[j]['ok'] and sha(code)==rec[j]['sha']
            score=read(SRC/'scores'/(sha(refs[i]+fp+code)+'.json'))
            timeouts+=int(score['timeout'])
            scores[j]={k:score[k] for k in fields}
            assert all(0<=v<=1.000001 for v in scores[j].values())
        rows[i]={a:scores[row['picks'][a]] for a in ARMS}
        assert all(rows[i]['kernel'][k]==history[i]['after'][k] for k in fields)
    assert timeouts==r['timeouts'] and len(rows)==200
    pin(OUT/'paired.json',rows)
    metrics={}
    for k in fields:
        base,ordered,shuffled=[np.array([rows[i][a][k] for i in sorted(rows)],float) for a in ARMS]
        assert abs(base.mean()-old['metrics'][k]['new'])<1.e-9
        metrics[k]=dict(ordered=summary(base,ordered),shuffled=summary(base,shuffled))
    main=metrics[NORM]
    ok=passed(main['ordered'],main['shuffled'],[metrics[k]['ordered'] for k in fields[1:]],timeouts)
    choices=[r['picks'] for r in seal['rows'].values()]
    pin(OUT/'report.json',dict(status='completed',passed=ok,n=len(rows),timeouts=timeouts,
        weight=cfg['weight'],metrics=metrics,grid=seal['grid'],scoring=fp,replayed=len(rows),
        complete=sum(r['complete'] for r in seal['rows'].values()),
        changed={a:sum(p[a]!=p['kernel'] for p in choices) for a in ARMS[1:]},
        valid_single={a:sum(bool(r[a]['valid_single']) for r in rows.values()) for a in ARMS},
        protocol=seal['protocol'],seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json')))


def run():
    import fcntl
    from iter2_joint import pin
    with (LEARN/'lock').open('r') as f:fcntl.flock(f,fcntl.LOCK_SH)
    weight=release()
    if weight is None:
        print('gate_not_met')
        return
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=dict(script=digest(Path(__file__)),source=digest(LEARN/'report.json'),weight=weight,
            blind=digest(SRC/'sealed.json'),kernel=digest(PRIOR/'sealed.json'),admitted=digest(SRC/'admitted.json'),
            cases=digest(SIM/'phase1_cases.jsonl'),seed=42,draws=10000,
            files={k:digest(Path(k+'.py')) for k in ('iter16_transfer','iter14_transfer','iter9_selective','iter2_library')},
            scope='Dev-Mine 200. Same three neighbors and eligibility. Incomplete material triples retain kernel.',
            gate='Ordered Norm gain >=.010, paired lower95>0, above camera shuffle, Raw/Scale/valid nondecreasing, zero timeouts.')
        pin(OUT/'protocol.json',cfg)
        if not (OUT/'sealed.json').exists():select(cfg)
        if not (OUT/'report.json').exists():assess(cfg)
        print('completed')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(15)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    run()

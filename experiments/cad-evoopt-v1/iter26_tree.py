"""Only change the regression model on the train-library triples. No validation or test access."""
import sys,os,time,fcntl
from pathlib import Path
import numpy as np
from bench_manifest import digest,publish,read,write
from iter2_joint import pin
from iter26_inputs import OUT,check,CACHE,prior

LIB=CACHE.parent/'trees26verified'
sys.path.insert(0,str(LIB))
import scipy
import lightgbm as lgb
PARAM=dict(verbosity=-1,deterministic=True,force_col_wise=True,num_threads=4,
    learning_rate=.05,num_leaves=15,min_data_in_leaf=64,feature_fraction=.70,
    lambda_l2=1.,max_bin=63,seed=42)
ROUNDS=320


def state(phase):
    publish(OUT/'state.json',dict(phase=phase,at=time.time(),pid=os.getpid(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def objective(pred,data):
    # L=(sum e^2 + 3 sum (e - group_mean(e))^2)/8. Identity upper-bounds its Hessian.
    e=(pred-data.get_label()).reshape(-1,3)
    return (e-.75*e.mean(axis=1,keepdims=True)).ravel(),np.ones_like(pred)


def train():
    assert lgb.__version__=='4.6.0' and scipy.__version__=='1.15.3'
    assert all(Path(m.__file__).is_relative_to(LIB) for m in (lgb,scipy))
    old=check()
    src=read(OUT/'inputs.json')
    assert digest(CACHE)==src['cache'] and src['queries']==old['queries']
    assert src['script']==digest(Path('iter26_inputs.py'))
    pin(OUT/'protocol.json',dict(inputs=digest(OUT/'inputs.json'),script=digest(Path(__file__)),
        software={p.name:digest(p) for p in LIB.glob('*.whl')},params=PARAM,rounds=ROUNDS,
        primary='Tree vs fixed kernel and refit squared, same relative squared objective. Negative: shuffle within query.',
        gate='All 2000 and stable 1982 each >=+.005 with paired CI low >0 over both, exceeds permutation.',
        followup='Only if passed proceed to OCCT development comparison.'))
    with np.load(CACHE,allow_pickle=False) as a:x,y,h=a['x'],a['y'],a['h']
    assert x.shape==(7985,3,src['d']) and h.shape==(2000,3,src['d'])
    choices={k:old['choices'][k] for k in ('kernel','squared')}
    models={}
    for name,label in [('tree',y),('permuted',np.random.default_rng(42).permuted(y,axis=1))]:
        state(name)
        ds=lgb.Dataset(x.reshape(-1,x.shape[-1]),label=label.ravel())
        model=lgb.train(dict(PARAM,objective=objective),ds,num_boost_round=ROUNDS)
        p=OUT/(name+'.txt')
        write(p,model.model_to_string().encode(),immutable=True)
        models[name]=digest(p)
        t=h.reshape(-1,h.shape[-1])
        pred=model.predict(t,num_threads=4)
        assert np.isfinite(pred).all()
        loaded=lgb.Booster(model_file=str(p)).predict(t,num_threads=4)
        np.testing.assert_allclose(loaded,pred,atol=1.e-10,rtol=0)
        choices[name]=pred.reshape(-1,3).argmax(1).tolist()
    pin(OUT/'sealed.json',dict(queries=old['queries'],choices=choices,weights=models,protocol=digest(OUT/'protocol.json')))


def evaluate():
    lock=read(OUT/'sealed.json')
    assert lock['protocol']==digest(OUT/'protocol.json') and lock['queries']==check()['queries']
    assert read(OUT/'protocol.json')['script']==digest(Path(__file__))
    assert all(digest(OUT/(k+'.txt'))==v for k,v in lock['weights'].items())
    folder=prior.PAIRS
    assert digest(folder/'labels.json')==read(folder/'report.json')['labels']
    rows=read(folder/'labels.json')[prior.NFIT:]
    assert [r['i'] for r in rows]==lock['queries']
    y=np.array([r['scores'] for r in rows])
    stable=y[:,:,1].max(1)<=.005*read(folder/'protocol.json')['pose_grid']**2
    assert stable.sum()==1982
    truth=y[:,:,0]
    scores={k:truth[np.arange(len(rows)),a] for k,a in lock['choices'].items()}
    def evaluate_group(mask):
        cur=scores['tree'][mask]
        diff={k:prior.summary(v[mask],cur) for k,v in scores.items() if k!='tree'}
        gate=all(diff[k]['delta']>=.005 and diff[k]['ci95'][0]>0 for k in ('kernel','squared'))
        gap=truth[mask].max(1)-cur
        return dict(n=len(cur),comparisons=diff,top=int((gap<=1.e-6).sum()),regret_over_30=int((gap>.30).sum()),
            passed=bool(gate and diff['permuted']['delta']>0))
    full=evaluate_group(np.ones(len(rows),bool))
    clean=evaluate_group(stable)
    pin(OUT/'report.json',dict(status='completed',n=len(rows),fit=7985,d=read(OUT/'inputs.json')['d'],
        metric='train-only approximate ray IoU',all=full,clean=clean,passed=full['passed'] and clean['passed'],
        protocol=lock['protocol'],seal=digest(OUT/'sealed.json')))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    os.umask(0o077)
    os.nice(12)
    with (OUT/'train.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            state('verify')
            train()
            state('evaluate')
            evaluate()
            state('completed')
        except Exception:
            state('attention_required')
            raise

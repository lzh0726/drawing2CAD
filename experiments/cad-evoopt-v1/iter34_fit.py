"""Does the arrangement of visible face boundaries resolve material ambiguity?"""
import fcntl,os,time
from pathlib import Path
import numpy as np
from bench_manifest import digest,read,publish
from iter2_joint import pin
import iter16_kernel as k
from iter14_rank import volume,summary,I,PAIRS,NFIT,inputs,rank,population,BANK
from iter34_chords import OUT as SOURCE,FEATURES

OUT=I/'face_estimator'


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def protocol():
    return dict(inputs=digest(SOURCE/'protocol.json'),base=digest(k.OUT/'report.json'),
        training=digest(PAIRS/'report.json'),implementation={f:digest(Path(f)) for f in [
        'iter34_chords.py','iter34_fit.py','iter16_kernel.py','iter14_rank.py','iter14_volume.py','iter5_pairs.py']},
        scope='Train library only. Same 9738 auxiliary labels, exclude all queries and matching descriptors. No formal validation.',
        arms=['old','ordered','scrambled'],change='Add a Laplace kernel of weight .6 over standardized 528 visible-width features. Fixed ridge .08.',
        screen='On 7985 reliable fitting queries: >=5% lower MAE of log normalized volume than old, positive paired lower95 vs both old and within-cell shuffle.',
        test='On 2000 and stable 1982 internal held queries: >=.005 over old and lower95 positive, mean above shuffle. Do not promote to test500.')


def normalize(x,idx):
    ref=x[idx].astype(float)
    return np.ascontiguousarray(np.clip((x-ref.mean(0))/ref.std(0).clip(1.e-6),-4,4)/np.sqrt(x.shape[1]),dtype='f')


def local(x,y):
    d=np.square(x).sum(1)[:,None]+np.square(y).sum(1)-2*(x@y.T)
    return .6*np.exp(-np.sqrt(np.maximum(0,d)))


def check():
    u=np.random.default_rng(42).uniform(size=(40,11))
    ids=np.arange(23)
    a=normalize(u,ids)
    u[23:]+=10000
    assert np.array_equal(normalize(u,ids)[:23],a[:23])
    x=a[:23]
    want=.6*np.exp(-np.linalg.norm(x[:,None,:]-x[None,:,:],axis=2))
    K=local(x,x)
    np.fill_diagonal(K,.6)
    assert np.allclose(K,want,atol=1.e-5) and np.linalg.eigvalsh(K).min()>0
    assert np.allclose(local(x[:5],x[6:]),K[:5,6:],atol=1.e-6)


def predict(images,idx,q,masked,features,params,old):
    labels=volume.log_volume(masked[idx])
    assert len(idx)==9738 and np.isnan(masked[q]).all() and np.isfinite(labels).all()
    assert not np.isin(q,idx).any()
    x=k.design(images,params)
    bank=k.block(x,idx)
    n=len(idx)
    K=np.empty((n,n),dtype='f')
    H=np.empty((len(q),n),dtype='f')
    for rows,arr,phase in [(idx,K,'bank'),(q,H,'query')]:
        for i in range(0,len(rows),256):
            j=min(i+256,len(rows))
            arr[i:j]=k.kernel(k.block(x,rows[i:j]),bank)
            if not i%1024:state(phase,j)
    diag=1.+.2*np.square(bank[0]).sum(1)+.08
    with np.load(k.OUT/'kernel.npz',allow_pickle=False) as v:
        assert np.array_equal(v['ids'],idx)
        assert np.allclose(H@v['alpha']+v['avg'],old,atol=.0001)
    del bank,x
    out={'old':old}
    for col,name in enumerate(['ordered','scrambled']):
        state('fit_'+name)
        z=normalize(features[:,col],idx)
        base=z[idx]
        A=np.empty((n,n))
        for i in range(0,n,256):
            j=min(i+256,n)
            w=local(base[i:j],base[:j])
            A[i:j,:i]=K[i:j,:i]+w[:,:i]
            A[:i,i:j]=A[i:j,:i].T
            u=K[i:j,i:j]+w[:,i:j]
            A[i:j,i:j]=.5*(u+u.T)
        np.fill_diagonal(A,diag.astype(float)+.6)
        y=labels-labels.mean()
        alpha=np.linalg.solve(A,y)
        assert np.isfinite(alpha).all() and np.max(np.abs(A@alpha-y))<1.e-6
        del A
        pred=np.empty(len(q))
        for i in range(0,len(q),256):
            j=min(i+256,len(q))
            pred[i:j]=(H[i:j]+local(z[q[i:j]],base))@alpha+labels.mean()
        assert np.isfinite(pred).all()
        out[name]=pred
    return out


def screen(pairs,pred,good,g):
    items,train,held=population()
    assert not set(held).intersection(train)
    assert digest(BANK/'gallery.json')==read(BANK/'report.json')['gallery']
    ref=read(BANK/'gallery.json')
    src=pairs[:NFIT,0][good]
    assert len(src)==7985 and set(src)<=set(train)
    actual=volume.log_volume(np.array([ref[items[j]['id']] for j in src]))
    assert np.isfinite(actual).all()
    err={arm:np.abs(v[:NFIT][good]-actual) for arm,v in pred.items()}
    def report(mask):
        a,b,c=[err[t][mask] for t in ['old','ordered','scrambled']]
        return dict(n=len(a),old=float(a.mean()),ordered=float(b.mean()),scrambled=float(c.mean()),
                    gain=float(1-b.mean()/a.mean()),vs_old=summary(-a,-b)['ci95'],vs_scrambled=summary(-c,-b)['ci95'])
    r=report(np.ones(len(src),bool))
    assert abs(r['old']-read(k.OUT/'report.json')['errors']['mae_after'])<1.e-8
    multi=np.ptp(g[:NFIT][good,:,0],axis=1)>=.20
    return dict(passed=bool(r['gain']>=.05 and min(r['vs_old'][0],r['vs_scrambled'][0])>0),
        all=r,fill_spread=report(multi),low_fill=report(np.asarray([ref[items[j]['id']][0] for j in src])<=.30))


def rank_test(images,pairs,g,pred,model):
    p=pairs[NFIT:]
    unique,b=np.unique(p,return_inverse=True)
    b=b.reshape(-1,4)
    v,a=rank.extract(images[unique],b)
    x=rank.design(v,g[NFIT:],a,'matched')
    extra=k.old.extra_features(images[unique],b,g[NFIT:],np.zeros(len(unique)))
    picks={arm:k.apply_candidate(x,g[NFIT:],extra,z[NFIT:],model).argmax(1).tolist() for arm,z in pred.items()}
    assert picks['old']==read(k.OUT/'sealed.json')['new']
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),picks=picks,queries=p[:,0].tolist()))
    rows=read(PAIRS/'labels.json')[NFIT:]
    assert len(rows)==2000 and p[:,0].tolist()==[t['i'] for t in rows]
    data=np.asarray([t['scores'] for t in rows])
    stable=data[:,:,1].max(1)<=.005*read(PAIRS/'protocol.json')['pose_grid']**2
    assert stable.sum()==1982
    y={t:data[np.arange(len(p)),j,0] for t,j in picks.items()}
    def assess(mask):
        a,b,c=[y[t][mask] for t in ['old','ordered','scrambled']]
        r=summary(a,b)
        return dict(real=r,shuffled=summary(a,c),passed=bool(r['delta']>=.005 and r['ci95'][0]>0 and b.mean()>c.mean()))
    return dict(all=assess(np.ones(len(p),bool)),stable=assess(stable),seal=digest(OUT/'sealed.json'))


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    check()
    pin(OUT/'protocol.json',protocol())
    state('await_images')
    with (SOURCE/'lock').open('r') as f:fcntl.flock(f,fcntl.LOCK_SH)
    data=read(SOURCE/'report.json')
    assert data['protocol']==digest(SOURCE/'protocol.json') and data['features']==digest(FEATURES)
    assert read(SOURCE/'protocol.json')['script']==digest(Path('iter34_chords.py'))
    assert protocol()==read(OUT/'protocol.json')
    state('inputs')
    orig=read(k.OUT/'report.json')
    assert orig['passed'] and orig['predictions']==digest(k.OUT/'predictions.json')
    assert orig['ranking']['seal']==digest(k.OUT/'sealed.json')
    v=read(k.OUT/'predictions.json')
    assert v['kernel']==digest(k.OUT/'kernel.npz')
    _,images,pairs,masked,ids,g,good,_=inputs()
    _,params,model=k.source()
    q=pairs[:,0]
    assert v['queries']==q.tolist()
    idx=ids[np.isfinite(masked[ids]).all(1)]
    pred=predict(images,idx,q,masked,np.load(FEATURES,allow_pickle=False),params,np.asarray(v['new']))
    pin(OUT/'predictions.json',dict(queries=q.tolist(),values={a:p.tolist() for a,p in pred.items()}))
    evaluation=screen(pairs,pred,good,g)
    pin(OUT/'screen.json',evaluation)
    res={}
    if evaluation['passed']:
        state('held')
        res=rank_test(images,pairs,g,pred,model)
    ok=evaluation['passed'] and res['all']['passed'] and res['stable']['passed']
    pin(OUT/'report.json',dict(status='completed',protocol=digest(OUT/'protocol.json'),passed=bool(ok),
        predictions=digest(OUT/'predictions.json'),screen=evaluation,ranking=res,source=digest(SOURCE/'report.json')))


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

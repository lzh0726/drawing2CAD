"""Dev-only screen of the 24 proper coordinate-axis orientations, without test references."""
import os, fcntl, time
from pathlib import Path
import cv2
import numpy as np
from bench_manifest import RUN, MAN, SIM, digest, read, lines, publish
from iter2_joint import pin
from iter3_upright import CAMS, permutation, D, ix, OUT as PREV

OUT=RUN/'iteration2/axis_search'
# Apply the first rotation, then the Z rotation. No mirror transforms.
TILTS=(('y',0),('y',180),('x',90),('x',-90),('y',90),('y',-90))
AXES={'x':(1,0,0),'y':(0,1,0),'z':(0,0,1)}


def state(phase,**extra):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**extra))


def turns(k):
    assert 0<=k<24
    return [v for v in (TILTS[k//4],('z',90*(k%4))) if v[1]]


def rotation(k):
    r=np.eye(3,dtype=int)
    for axis,angle in turns(k):
        x,y,z=AXES[axis]
        cross=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
        r=np.linalg.matrix_power(np.outer(AXES[axis],AXES[axis])+cross,(angle//90)%4)@r
    return r


def basis(view):
    fwd=view/np.linalg.norm(view)
    right=np.cross([0,0,1],fwd)
    right/=np.linalg.norm(right)
    return np.stack([right,-np.cross(fwd,right)])


def projections(k):
    # Map a library pixel at camera d to a query pixel at camera R d.
    r=rotation(k)
    result=[]
    for d in CAMS:
        j=np.where((CAMS==r@d).all(1))[0].item()
        m=basis(CAMS[j])@r@basis(d).T
        assert np.allclose(m.T@m,np.eye(2)) and np.isclose(np.linalg.det(m),1)
        result.append((j,m))
    return result


def verify():
    points=np.random.default_rng(42).normal(size=(512,3))
    assert len({rotation(k).tobytes() for k in range(24)})==24
    for k in range(24):
        mat=rotation(k)
        assert round(np.linalg.det(mat))==1
        views=projections(k)
        assert sorted(j for j,_ in views)==list(range(8))
        if k<4:assert [j for j,_ in views]==permutation(k)
        for d,(j,m) in zip(CAMS,views):
            assert np.allclose(points@basis(d).T@m.T,points@mat.T@basis(CAMS[j]).T,atol=1.e-9)
            if k<8:assert np.allclose(m,np.eye(2)*(1 if k<4 else -1))


def inverse_view(imgs,views,k):
    if k<4:return [imgs[j] for j,_ in views]
    if k<8:return [np.ascontiguousarray(imgs[j][::-1,::-1]) for j,_ in views]
    center=np.array([127.5,127.5])
    return [cv2.warpAffine(imgs[j],np.column_stack((m,center-m@center)),(256,256),
            flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderValue=(255,255,255)) for j,m in views]


def transform(code,k):
    return code.rstrip()+''.join(f'\nresult = result.rotate((0,0,0),{AXES[a]},{v})' for a,v in turns(k))


def prepare(rows):
    verify()
    photos=[[cv2.imread(p,cv2.IMREAD_COLOR) for p in r['images']] for r in rows]
    data=[]
    omitted=set()
    for k in range(24):
        views=projections(k)
        for images in photos:
            x,h=ix.describe(inverse_view(images,views,k))
            data.append(x)
            omitted.add(h)
    return np.stack(data).astype('float32'),omitted


def search(rows):
    x,omit=prepare(rows)
    n=0
    excluded=0
    xnorm=(x*x).sum(2)
    planes=[np.ascontiguousarray(x[:,j]) for j in range(3)]
    pools=[[] for _ in x]
    for part in read(ix.ROOT/'index.json'):
        file=ix.path(part['shard'])
        assert digest(file)==part['sha']
        with np.load(file,allow_pickle=False) as z:
            y=z['desc'].astype('float32')
            ids,keys=z['ids'],z['keys']
        val=np.zeros((len(x),len(y)),np.float32)
        for j,w in enumerate((.55,.30,.15)):
            b=np.ascontiguousarray(y[:,j])
            dot=planes[j]@b.T
            val+=w*dot/(xnorm[:,j,None]+np.square(b).sum(1)-dot+1.e-6)
        skip=np.isin(keys,list(omit))
        excluded+=int(skip.sum())
        val[:,skip]=-1.
        idx=np.argpartition(-val,7,axis=1)[:,:8]
        for i,chosen in enumerate(idx):
            pools[i].extend((float(val[i,t]),str(ids[t]),str(keys[t])) for t in chosen if val[i,t]>=0)
            pools[i]=sorted(pools[i],key=lambda h:(-h[0],h[1]))[:8]
        n+=len(ids)
        state('retrieve',n=n,excluded=excluded)
    assert n==80698
    prior=read(PREV/'image_rank.json')
    assert digest(PREV/'image_rank.json')==read(PREV/'report.json')['seal']
    assert set(prior)=={q['id'] for q in rows}
    short={}
    maxima=[]
    for i,item in enumerate(rows):
        sid=item['id']
        opts=sorted([(s,k,a,b) for k in range(24) for s,a,b in pools[k*len(rows)+i]],key=lambda v:(-v[0],v[1],v[2]))
        seen=set()
        selected=[]
        for s,k,a,b in opts:
            if b in seen:continue
            seen.add(b)
            selected.append(dict(sim=s,turn=k,id=a,key=b))
            if len(selected)==8:break
        assert len(selected)==8 and len({t['id'] for t in selected})==8
        for k in range(4):
            prev=next((v for v in prior[sid] if v['turn']==k and v['key'] not in omit),None)
            assert prev and abs(pools[k*len(rows)+i][0][0]-prev['sim'])<1.e-5
        best=[max(v[0] for v in opts if v[1]<limit) for limit in [1,4,8,24]]
        maxima.append(best)
        short[sid]=dict(options=selected,exact_excluded=0,identity=best[0])
    # Exclusion count is global over the query union, not per-query.
    pin(OUT/'shortlist.json',short)
    scores=np.array(maxima)
    modes={}
    for j,r in enumerate((1,4,8,24)):
        diff=scores[:,j]-scores[:,0]
        modes[str(r)]=dict(mean=float(scores[:,j].mean()),delta=float(diff.mean()),
            gain_ge_02=int(sum(diff>=.02)),gain_ge_05=int(sum(diff>=.05)))
    passed=modes['24']['gain_ge_02']>=10
    pin(OUT/'report.json',dict(n=len(rows),pool=n,excluded=excluded,methods=modes,advance=passed,
        metric='image similarity only',protocol=digest(OUT/'protocol.json'),seal=digest(OUT/'shortlist.json')))
    state('completed')


def main():
    rows=lines(MAN/'image_dev.jsonl')
    assert digest(MAN/'bench.jsonl')==read(RUN/'manifest_audit.json')['blind_manifest']
    assert len(rows)==len({r['id'] for r in rows})==60 and all(r in lines(MAN/'bench.jsonl') for r in rows)
    assert digest(ix.ROOT/'index.json')==read(D.parent/'protocol.json')['bank']
    assert digest(ix.PARENT)==read(SIM/'split_audit.json')['pool_candidates_sha256']
    assert not {q['id'] for q in rows}.intersection(q['id'] for q in lines(ix.PARENT))
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),gallery=digest(ix.ROOT/'index.json'),
        images=digest(MAN/'image_dev.jsonl'),baseline=digest(D/'sealed.json'),source=digest(ix.PARENT),
        hypotheses='24 proper rotations add new training structures. Compare identity, upright 4, flips 8 and 24; 60 development queries only.',
        coarse='advance if at least 10 cases improve by .02 or more, same as upright screen',
        primary='Preserve incumbent unless best eligible new candidate improves .4 reg + .6 wire by >.010 and reg drops <=.015. Only 3 distinct library items allowed as additions.',
        gate='all 60: Norm gain >=.010, paired lower 95>0; Raw, Scale and validity not worse; no timeout.'))
    state('projection')
    search(rows)


if __name__=='__main__':
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:main()
            except Exception:
                state('attention_required')
                raise

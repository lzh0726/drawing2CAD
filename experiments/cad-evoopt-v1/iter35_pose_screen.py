"""Blind Dev60 pose screen. No CAD execution, target solid or outcome lookup."""
import os
from pathlib import Path
import numpy as np
from bench_manifest import MAN, RUN, digest, lines, read

I=RUN/'iteration2'
OUT=I/'pose_recheck'
SRC=I/'common_geometry'
STORE=Path('/data/lzh/cache/cad_evoopt_v1')
DROP=.015
GAIN=.020
XY=np.indices((32,32))[::-1].reshape(2,-1).T-15.5


def silhouettes(desc):
    assert desc.shape==(3,8192) and desc.dtype==np.uint8
    return desc[0].reshape(8,32,32).astype(float)/255


def orient(src,views):
    """iter11 maps source camera d to j. Sample from d with the inverse map."""
    idx=np.argsort([j for j,_ in views])
    m=np.stack([a for _,a in views])[idx]
    src=src[idx]
    if np.allclose(m,np.eye(2)):return src
    if np.allclose(m,-np.eye(2)):return src[:,::-1,::-1]
    # One common change of max span for tilted axes. No centering per view.
    points=[(XY[(x>.5*x.max()).ravel()],a) for x,a in zip(src,m) if x.max()>0]
    if not points:return src
    span=max(np.ptp(p,axis=0).max() for p,_ in points)+1
    tilted=max(np.ptp(p@a.T,axis=0).max() for p,a in points)+1
    uv=(XY@m)*(tilted/span)+15.5
    x,y=np.floor(uv).astype(int).transpose(2,0,1)
    u,v=uv.transpose(2,0,1)-[x,y]
    z=np.zeros_like(u)
    for dx,wx in ((0,1-u),(1,u)):
        for dy,wy in ((0,1-v),(1,v)):
            a,b=x+dx,y+dy
            inside=(a>=0)&(b>=0)&(a<32)&(b<32)
            z+=wx*wy*inside*src[np.arange(8)[:,None],b.clip(0,31),a.clip(0,31)]
    return z.reshape(src.shape)


def score(ref,pred):
    union=np.maximum(ref,pred).sum((1,2))
    return float(np.mean(np.minimum(ref,pred).sum((1,2))/np.maximum(union,1e-12)))


def select(ref,src,plans):
    scores=[score(ref,orient(src,views)) for views in plans]
    assert len(scores)==24 and scores[0]==score(ref,src)
    k=int(np.argmax(scores))
    return dict(k=k,identity=scores[0],best=scores[k],gain=scores[k]-scores[0])


def summarize(groups):
    counts={}
    for key in ('blocked','blocked_both','crossed','strong'):
        counts[key]=dict(programs=0,cases=0)
    for group in groups.values():
        rows=group['rows']
        old=rows[group['incumbent']]
        seen=set()
        for row in rows.values():
            if row['reg']>=old['reg']-DROP:continue
            flags=['blocked']
            if row['identity']<old['identity']-DROP:
                flags.append('blocked_both')
                if row['best']>=old['identity']-DROP:
                    flags.append('crossed')
                    if row['gain']>=GAIN and row['reg']+row['gain']>=old['reg']-DROP:
                        flags.append('strong')
            for key in flags:
                counts[key]['programs']+=1
                seen.add(key)
        for key in seen:counts[key]['cases']+=1
    return counts


def main():
    import iter11_pose as pose
    from iter2_joint import pin
    from iter2_index import query
    pose.verify()
    plans=[pose.projections(k) for k in range(24)]
    r=read(SRC/'report.json')
    assert r['passed'] and r['status']=='completed' and r['seal']==digest(SRC/'sealed.json')
    data=read(SRC/'sealed.json')
    assert data['protocol']==r['protocol']==digest(SRC/'protocol.json')
    render=I/'render_dev'
    assert read(SRC/'protocol.json')['render']==digest(render/'sealed.json')
    assert read(render/'sealed.json')['protocol']==digest(render/'protocol.json')
    images=MAN/'image_dev.jsonl'
    assert digest(images)==read(render/'protocol.json')['queries']
    queries=lines(images)
    assert len(queries)==len(data['groups'])==60 and {q['id'] for q in queries}==data['groups'].keys()
    pin(OUT/'protocol.json',dict(source=r['seal'],images=digest(images),script=digest(Path(__file__)),
        pose=digest(Path(pose.__file__)),index=digest(Path('iter2_index.py')),drop=DROP,min_gain=GAIN,
        method='24 proper rotations, shared scale, mean per-view soft min/max silhouette IoU, identity first',
        crossed='Blocked at both registered 256 and identity 32, eligible after rotation vs original incumbent 32',
        strong='Crossed with gain >= min_gain and original registration plus gain within drop'))
    groups={}
    for q in queries:
        i=q['id']
        g=data['groups'][i]
        ref=silhouettes(query(q)[0])
        rows={}
        for h in sorted(set(g['keys'].values())):
            v=data['values'][h]
            assert v['ok'] and v['sha']==h and v['id']==i
            file=STORE/('common_geometry' if v['generated_render'] else 'render_dev')/(h+'.npy')
            assert digest(file)==v['file']
            rows[h]=dict(reg=v['reg'],**select(ref,silhouettes(np.load(file,allow_pickle=False)),plans))
        groups[i]=dict(incumbent=g['keys'][g['winner']],rows=rows)
    assert sum(len(g['rows']) for g in groups.values())==len(data['values'])==308
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),groups=groups))
    sealed=read(OUT/'sealed.json')
    pin(OUT/'report.json',dict(status='completed',n=60,programs=308,protocol=sealed['protocol'],
        seal=digest(OUT/'sealed.json'),metric='32px silhouette proxy only, requires full-resolution confirmation',
        **summarize(sealed['groups'])))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    main()

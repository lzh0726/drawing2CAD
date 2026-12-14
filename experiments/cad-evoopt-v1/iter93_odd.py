"""Trace odd intervals in the four previously registered training queries. No score replacement."""
import os
from pathlib import Path
import numpy as np
from bench_manifest import read,digest
from iter2_joint import pin
from iter5_interval import iou,geom,events,shape
from iter5_voxel import meshes
from iter77_datum import geometry
import iter89_held as h

OUT=h.OUT.parent/'odd_intervals'
SOURCE='22291f3964d8dea43126c0a17d2f043dc89c2c351aa7d4470b157ec0c50240f8'


def trace(x,y,side):
    value,odd=iou(x,y,side)
    if not odd:return value,0,0,0
    a,b=x[0],y[0]
    lo=np.maximum(a.min((0,1)),b.min((0,1)))
    dims=np.minimum(a.max((0,1)),b.max((0,1)))-lo
    axes=np.argsort(-dims)
    scale=np.array([side/dims[axes[0]],side/dims[axes[1]],1.])
    def counts(t):
        heads,links,_=events(np.ascontiguousarray((t-lo)[:,:,axes]*scale),side)
        n=np.zeros(len(heads),int)
        while np.any(heads>=0):
            j=heads>=0
            n[j]+=1
            heads[j]=links[heads[j]]
        return n
    l,r=counts(a),counts(b)
    bad_l=(l%2==1)&(r>0)
    bad_r=(r%2==1)&(l>0)
    assert (bad_l|bad_r).sum()==odd
    return value,odd,int(bad_l.sum()),int(bad_r.sum())


def check(a,b,side):
    pairs=list(zip(a[:3],b[:3]))
    for sign in ((1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1)):
        pairs.append(((a[3][0]*sign,a[3][1]),b[3]))
    vals=[trace(x,y,side) for x,y in pairs]
    return dict(best=max(r[0] for r in vals),odd=max(r[1] for r in vals),
                peer=max(r[2] for r in vals),target=max(r[3] for r in vals))


def run():
    assert digest(h.OUT/'report.json')==SOURCE
    report=read(h.OUT/'report.json')
    for f,k in [('paired','pairs'),('sealed','seal'),('protocol','protocol')]:
        assert digest(h.OUT/(f+'.json'))==report[k]
    test={}
    for f in (h.OUT/'scores').glob('*.json'):
        v=read(f)
        assert v['seal']==report['seal']
        if v['odd']:test[v['i']]=v['odd']
    assert len(test)==report['odd']==4
    items,pool,anchors=h.inputs()
    assert pool==read(h.OUT/'protocol.json')['pool'] and anchors==read(h.OUT/'protocol.json')['anchors']
    data=read(h.OUT/'paired.json')
    rows=read(h.OUT/'sealed.json')['rows']
    blobs=dict(meshes(items,sorted({j for i in test for j in pool[i]})))
    output=[]
    for i,count in sorted(test.items()):
        q,*pp=pool[i]
        truth=geom(blobs[q])
        r=rows[i]
        orig,after=r['choices']['geometry']
        anchor=anchors['geometry'][i]
        assert orig==after==anchor
        scores=[]
        for k,edit in enumerate(r['edits']):
            if edit is None:continue
            u=blobs[pp[k]]
            a=geom(u)
            c,_=geometry(u)
            b=shape((a[0][0]-c)*edit[0]+c)
            b=((b[0][0]+edit[1],b[0][1]),*b[1:])
            measured={str(n):[check(z,truth,n) for z in (a,b)] for n in (96,192,288)}
            for t,key in enumerate(('original','fitted')):
                assert abs(measured['96'][t]['best']-data[key][i][k])<1.e-8
            scores.append(dict(slot=k,selected=k==anchor,values=measured))
        assert max(e['values']['96'][1]['odd'] for e in scores)==count
        output.append(dict(index=i,selected=anchor,old_clean=data['clean'][i],details=scores))
    pin(OUT/'report.json',dict(n=len(test),protocol=digest(OUT/'protocol.json'),status='completed',audit=output,
        selection_differences=0,notes='Diagnostic only. No amendments to the primary gain, sample set or gate.'))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    OUT.mkdir(exist_ok=True)
    pin(OUT/'protocol.json',dict(source=SOURCE,script=digest(Path(__file__)),metric=digest(Path('iter5_interval.py')),
        scope='Audit all changed candidates for the four held training queries with odd rays, per operand at 96,192,288.'))
    if not (OUT/'report.json').exists():run()

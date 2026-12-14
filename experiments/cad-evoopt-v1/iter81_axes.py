"""Transfer the locked axis adjustment to rotated retrievals without resampling images."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import pyarrow.parquet as pq
from bench_manifest import lines
from iter2_library import ix
from iter11_pose import rotation,projections
from iter73_physical import affine
from iter77_datum import delta
from iter79_large import active
from iter71_stretch import decide
import iter66_voted as vote
import iter68_stretch as stretch


def widths(images):
    result=[]
    for img in images:
        mask=cv2.inRange(img,(0,0,0),(232,232,232))
        contours=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        hull=cv2.convexHull(np.concatenate(contours)).reshape(-1,2)
        result.append(np.ptp(hull@stretch.UV.T,axis=0))
    return np.stack(result)


def rotated(w,k):
    # projections maps a library view i to query view j, with pixel map M.
    result=np.empty((8,12))
    for i,(j,m) in enumerate(projections(k)):
        dots=np.abs((stretch.UV@m)@stretch.UV.T)
        take=dots.argmax(1)
        assert sorted(take)==list(range(12)) and np.allclose(dots.max(1),1.,atol=1.e-12,rtol=0)
        result[j]=w[i,take]
    return result


def sources(expected):
    shards=defaultdict(list)
    for meta in lines(ix.PARENT):
        if meta['id'] in expected:shards[meta['shard']].append(meta)
    cols=['uuid','stl_file',*['image_'+str(i) for i in range(8)]]
    def load(entry):
        shard,batch=entry
        path=(ix.TRAIN/shard).resolve()
        assert path.is_relative_to(ix.TRAIN/'data/train')
        table=pq.read_table(path,columns=cols,use_threads=False)
        values={}
        for m in batch:
            i,j=m['id'],m['row']
            assert table.column('uuid')[j].as_py()==i
            photos=[cv2.imdecode(np.frombuffer(table.column(c)[j].as_py(),dtype=np.uint8),cv2.IMREAD_COLOR) for c in cols[2:]]
            desc,key=ix.describe(photos)
            assert key==expected[i]
            values[i]=(table.column('stl_file')[j].as_py(),desc[0],widths(photos))
        return values
    assets={}
    with ThreadPoolExecutor(3) as pool:
        for group in pool.map(load,shards.items()):assets.update(group)
    assert assets.keys()==expected.keys()
    return assets


def proposal(asset,k,grid,geometry,target,forecasts):
    blob,mask,w=asset
    c,d,_,_=geometry
    r=rotation(k)
    p=stretch.original(blob,mask)
    old=stretch.measure(p)
    if old is None or not np.array_equal(vote.orient(old,k),grid):return 'replay',None
    peer=rotated(w,k)
    oriented=p@r.T
    j=stretch.spans(oriented)
    x=stretch.fit(j,target,peer)
    if x is None or not stretch.accept(j,stretch.spans(oriented*x),target,peer):return 'views',None
    scale=x*d.max()/(d*x).max()
    if not active(dict(variants=[[scale]])):return 'small',None
    # Voxelize in the source frame to preserve the original integration axis.
    fresh=stretch.measure(p*(np.abs(r).T@x))
    if fresh is None:return 'mesh',None
    trial=vote.orient(fresh,k)
    if np.array_equal(trial,grid):return 'same',None
    states=np.stack([grid,grid,trial])[None].astype(float)/255
    scores=np.stack([vote.s.train.agreement(z[None],states) for z in forecasts],axis=1)
    if decide(scores)[0,1]!=2:return 'vote',None
    if vote.select(grid,*forecasts):return 'cut',None
    return 'proposed',x


def program(code,geometry,x):
    c,d,_,_=geometry
    text,scale=affine(code,c,d,x)
    move=delta(c,d,scale)
    if max(abs(move))>1.e-7*d.max():
        text+='\nresult = result.translate('+repr(tuple(move.tolist()))+')'
    return text,scale,move

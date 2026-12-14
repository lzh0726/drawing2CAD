"""Read-only diagnostic of overfill and missed material on the 384 camera probes."""
import os
from pathlib import Path
import numpy as np
import torch
from iter37_hull import F,D,NEW,OUT,Network,digest,read,pin,measure,describe,features,summary
from iter14_rank import BANK,population,PAIRS


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    fit=read(F/'fit.json')
    assert fit['weights']==digest(F/'network.pt') and fit['protocol']==digest(F/'protocol.json')
    assert fit['split']==digest(F/'split.json')==read(OUT/'protocol.json')['split']
    assert read(OUT/'protocol.json')['script']==digest(Path('iter37_hull.py'))
    assert read(D/'report.json')['grid']['grid']==digest(NEW)
    assert read(BANK/'report.json')['gallery']==digest(BANK/'gallery.json')
    assert read(BANK/'protocol.json')['fields'][0]=='fill'
    gallery=read(BANK/'gallery.json')
    cases,train,_=population()
    ids=np.array(read(F/'split.json')['check'])
    assert len(ids)==len(set(ids))==384 and np.isin(ids,train).all()
    assert not np.isin(ids,np.asarray(read(PAIRS/'neighbors.json'))[:,0]).any()
    model=Network()
    model.load_state_dict(torch.load(F/'network.pt',map_location='cpu',weights_only=True))
    model.eval()
    photos=torch.from_numpy(features())
    grid=np.load(NEW,mmap_mode='r',allow_pickle=False)
    a=measure(photos,ids,grid)
    b=measure(photos,ids,grid,model)
    assert describe(a)==read(OUT/'hull.json')
    fill=np.array([(gallery[cases[i]['id']] or [np.nan])[0] for i in ids])
    def stats(mask):
        return dict(direct=describe(a[mask]),learned=describe(b[mask]),paired=summary(a[mask,0,0],b[mask,0,0]))
    sparse=fill<=.30
    other=fill>.30
    assert sparse.any() and other.any()
    pin(OUT/'fill_diagnostic.json',dict(status='completed',script=digest(Path(__file__)),fit=digest(F/'fit.json'),
        gallery=digest(BANK/'gallery.json'),protocol=digest(OUT/'protocol.json'),
        purpose='384 non-query parts only. AABB fill <=0.30 versus >0.30. No tuning or new release.',
        missing=int(np.isnan(fill).sum()),low=stats(sparse),other=stats(other),all=stats(np.ones(len(ids),bool))))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(14)
    run()

"""Check physical dimensions and validity after sandbox execution at fractional thickness."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import numpy as np
from bench_manifest import RUN,digest
from iter2_joint import pin
from no_retrieval_fork import cp
import no_retrieval_slabs as slabs
import no_retrieval_spin_subvoxel as spindle

OUT=RUN/'no_retrieval/thin_smoke_v1'
def main():
    cp.OUT=OUT
    worker=cp.sandbox()
    x,y,z=np.indices((64,)*3)+.5-32
    radius=np.hypot(x,y)
    def band(x,l,h):return np.clip(np.minimum(x-l,h-x)+.5,0,1)
    items=[]
    for axis in range(3):
        for ri,ro in [(6.30,14.71),(12.18,12.87)]:
            field=band(radius,ri,ro)*band(z,-12.25,10.34)
            p=spindle.propose(np.moveaxis(field,2,axis),1.)[0]
            items.append(('spin',axis,p,np.insert([2*ro,2*ro],axis,22.59),np.pi*(ro*ro-ri*ri)*22.59))
        for w in [.3,1.7]:
            sheet=(abs(x)<23)&(abs(y)<17)&((x-5)**2+(y+3)**2>6**2)
            g=sheet*np.maximum(0,np.minimum(z+.5,w/2)-np.maximum(z-.5,-w/2))
            p=slabs.propose(np.moveaxis(g,2,axis),1.)[0]
            items.append(('slab',axis,p,np.insert([46.,34.],axis,w),(46*34-36*np.pi)*w))
    def test(item):
        name,axis,q,dims,v=item
        assert q['axis']==axis
        r=worker.sandbox_run(dict(exec_render=True,code=q['code'],cand_timeout=90,render_views=False),timeout=140)
        if not r.get('ok'):return dict(ok=False,name=name,axis=axis)
        m=r['report']
        dv=abs(m['volume']/v-1)
        de=float(np.max(np.abs(np.array(m['dimensions'])-dims)))
        return dict(name=name,axis=axis,ok=bool(m['valid_single'] and dv<.035 and de<.08),abs_dim=de,rel_vol=dv)
    with ThreadPoolExecutor(5) as pool:trials=list(pool.map(test,items))
    ok=sum(t['ok'] for t in trials)
    print(ok,'of',len(trials),[r for r in trials if not r['ok']])
    assert ok==len(trials)==12
    pin(OUT/'summary.json',dict(n=ok,trials=trials,files={n:digest(Path(n)) for n in
        ['no_retrieval_thin_smoke.py','no_retrieval_slabs.py','no_retrieval_spin_subvoxel.py']}))


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    main()

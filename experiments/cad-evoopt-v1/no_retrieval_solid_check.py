"""Synthetic OCCT exercise for step depths, centering and transverse bores."""
from concurrent.futures import ThreadPoolExecutor
import os
import numpy as np
import no_retrieval_layers as layers
import no_retrieval_carve as carve
from no_retrieval_fork import cp
from bench_manifest import RUN,digest
from pathlib import Path
from iter2_joint import pin


def main():
    cp.OUT=RUN/'no_retrieval/solid_smoke_v1'
    b=cp.sandbox()
    jobs=[]
    x,y,z=np.indices((64,)*3)+.5-32
    box=(abs(x)<14)&(abs(y)<12)&(abs(z)<10)
    a=box&((y-4)**2+(z+3)**2>=9)&((x+5)**2+(z-4)**2>=9)
    for mask in (a,a&((x-6)**2+(y+5)**2>=16)):
        for i in range(3):
            g=mask.transpose(np.roll(np.arange(3),i))
            q=carve.propose(g,2.)[0]
            jobs.append(('carve',i,q['code'],np.roll([56,48,40],i),g.sum()*8))
    stack=np.zeros_like(x)
    for j,(lo,hi,r) in enumerate(((9,17,9),(17,29,7),(29,39,5),(39,53,3))):
        stack[:,:,lo:hi]=((abs(x)<26-2*j)&(abs(y)<24-j)&((x-2)**2+(y+1)**2>r*r))[:,:,lo:hi]
        if j<2:continue
        for axis in range(3):
            prog=layers.propose(np.moveaxis(stack,2,axis),.5)[0]
            dims=np.insert([26.,24.],axis,(hi-9)*.5)
            jobs.append(('layers',axis,prog['code'],dims,stack.sum()/8))
    def test(item):
        kind,i,code,ext,v=item
        r=b.sandbox_run(dict(exec_render=True,code=code,cand_timeout=70,render_views=False),timeout=125)
        if not r['ok']:return dict(kind=kind,axis=i,ok=False)
        m=r['report']
        err=abs(m['volume']/v-1)
        return dict(kind=kind,axis=i,ok=bool(m['valid_single'] and np.allclose(m['dimensions'],ext,atol=.01) and err<.035),
                    volume_error=float(err),dims=m['dimensions'])
    with ThreadPoolExecutor(5) as ex:tests=list(ex.map(test,jobs))
    print(sum(t['ok'] for t in tests),'of',len(tests),[q for q in tests if not q['ok']])
    assert len(tests)==12 and all(t['ok'] for t in tests)
    pin(cp.OUT/'summary.json',dict(n=12,tests=tests,scripts={f:digest(Path(f)) for f in (
        'no_retrieval_solid_check.py','no_retrieval_layers.py','no_retrieval_carve.py','no_retrieval_extrude.py')}))


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    main()

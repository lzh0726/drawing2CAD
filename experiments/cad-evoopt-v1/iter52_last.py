"""Recheck a rotation against the same solid's sampled edges, without changing the datum."""
import os,fcntl
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import iter52_pool as p
from iter52_pool import OUT,read,digest,pin,sha,MINE,ix,pose,training_code,rank,state
from iter52_edges import instrument

TARGET='93836c28fe112803e3390b7afaf39455767c9abbc26ba3ad8d577f739b25b4c5'


def verify_boundary(src,raw,k,delta,vol,vnew):
    assert np.isclose(vnew,vol,rtol=1.e-6)
    assert raw.startswith(src.rstrip()) and 'before_turn' not in src
    paired=src.rstrip()+'\nbefore_turn = result'+raw[len(src.rstrip()):]
    mat=pose.rotation(k)
    bridge=instrument()
    checks=[]
    for _ in range(3):
        result=bridge.sandbox_run(dict(exec_render=True,code=paired,render_views=False,cand_timeout=90),timeout=130)
        assert result['ok']
        end=result['report']
        start=end['before_turn']
        assert start['valid'] and end['valid_single']
        d,c=[np.array(start[key]) for key in ('dimensions','center')]
        e,f=[np.array(end[key]) for key in ('dimensions','center')]
        assert min(d)>0 and np.allclose(e,abs(mat)@d,rtol=1.e-5,atol=1.e-5)
        assert np.allclose(f,mat@c+delta,atol=1.e-5*d.max())
        assert np.isclose(start['volume'],end['volume'],rtol=1.e-6) and np.isclose(start['volume'],vol,rtol=1.e-6)
        checks.append([float(max(abs(e-abs(mat)@d))),float(max(abs(f-mat@c-delta))),abs(end['volume']/start['volume']-1.)])
    pin(OUT/'boundary_result.json',dict(source=sha(src),target=sha(raw),points_per_edge=1025,checks=checks,
        worker=digest(OUT/'rotation_edges/cad_worker_a6000.py')))


def prepare(views,group):
    names=['iter52_pool','iter52_score','iter33_rank','iter8_material','iter11_pose','iter11_datum',
           'iter13_val','iter21_gap','iter16_transfer','iter8_rank','iter2_bank','iter2_library']
    pin(OUT/'protocol.json',dict(scripts={k:digest(Path(k+'.py')) for k in names},
        earlier=digest(MINE/'report.json'),index=digest(ix.ROOT/'index.json'),
        arm='expanded',scope='200 Dev-Mine only. Rebuild native source frames and replay 593 fixed + 39 visual choices before scoring 210 previously unscored pose candidates.',
        rule='Only a previously unused rotation-pool candidate may override current. Maximize smaller of geometry and kernel gains over current. Require both >.02. No missing geometry for either.',
        gate='Mean Norm gain >=.010, lower95>0, nondecreasing Raw, Scale and single, zero timeouts. No automatic release.'))
    binding=digest(OUT/'protocol.json')
    if (OUT/'sealed.json').exists():return
    bridge=pose.cp.sandbox()
    def process(i):
        f=OUT/'blind'/(i+'.json')
        x,y,normal,extra=group[i]
        if not f.exists():
            known=set()
            rows={}
            def add(key,entry,code):
                rows[key]=dict(code=code,sha=sha(code),source=entry['id'],key=entry['key'],turn=entry.get('turn',0))
            for j,v in enumerate(normal):
                code=training_code(v)
                h=sha(code)
                assert x['candidates'][j]['sha']==h
                known.add(h)
                if x['candidates'][j]['ok']:add('f'+str(j),v,code)
            visuals={}
            for j,v in enumerate(extra):
                src=training_code(v)
                k=v['turn']
                if not k and sha(src) in known:continue
                key='extra'+str(j)
                raw=pose.transform(src,k) if k else src
                visuals[key]=pose.visual(bridge,views[i],raw)
                if not visuals[key]['ok']:continue
                if k or key==y['answer']['choice']:
                    dims,ctr,vol=pose.frame(bridge,src)
                    delta,_=pose.offset(k,dims,ctr)
                    if np.linalg.norm(delta)>=1.e-6*dims.max():
                        raw+='\nresult = result.translate('+repr(tuple(delta.tolist()))+')'
                    size,center,vnew=pose.frame(bridge,raw)
                    mat=pose.rotation(k)
                    if sha(src)==TARGET:
                        assert k==7 and key!=y['answer']['choice']
                        verify_boundary(src,raw,k,delta,vol,vnew)
                    else:
                        assert np.allclose(size,abs(mat)@dims,rtol=1.e-5,atol=1.e-5)
                        assert np.allclose(center,mat@ctr+delta,atol=1.e-5*dims.max()) and np.isclose(vnew,vol,rtol=1.e-6)
                add(key,v,raw)
            old=y['answer']
            assert old['extra']==len(visuals) and old['usable']==sum(z['ok'] for z in visuals.values())
            assert pose.choose(x['candidates'][y['plans']['base']],visuals)==old['choice']
            prev=y['plans']['combined']
            current=old['choice'] if prev=='rotated' else 'f'+str(prev)
            if prev=='rotated':assert rows[current]['sha']==old['sha']
            pin(f,dict(id=i,protocol=binding,current=current,candidates=rows))
        row=read(f)
        assert row['id']==i and row['protocol']==binding and row['current'] in row['candidates']
        return i,row
    data={}
    with ThreadPoolExecutor(max_workers=6) as workers:
        for i,row in workers.map(process,group):
            data[i]=row
            if len(data)%5==0:state('replay',len(data))
    assert sum(len(v['candidates']) for v in data.values())==842
    state('rank')
    rank(views,data,binding)

def resume():
    key=digest(OUT/'protocol.json')
    assert key=='dd4d7b9aa8b4ece3aea79655580e77630d171d63a2518b0f7592e0f0b880f3da'
    assert all(digest(Path(k+'.py'))==v for k,v in read(OUT/'protocol.json')['scripts'].items())
    meta=OUT/'last_boundary.json'
    p.state('boundary')
    if not meta.exists():
        cache={f.name:digest(f) for f in (OUT/'blind').glob('*.json')}
        assert len(cache)==195 and not (OUT/'sealed.json').exists() and not any((OUT/'scores').iterdir())
        pin(meta,dict(prior=key,cache=cache,earlier=digest(OUT/'same_solid.json'),
            file=digest(Path(__file__)),check=digest(Path('iter52_edges.py')),affected=TARGET,
            change='Retain original datum, offset and volume guards; use paired parametric boundary extents for this one rotated extra only.'))
    prev=read(meta)
    assert prev['file']==digest(Path(__file__)) and prev['prior']==key
    assert prev['earlier']==digest(OUT/'same_solid.json')=='7eefe35288ec7a27d83329f8841152a13702b85dffdef443423b47bdf5ea8499'
    assert prev['check']==digest(Path('iter52_edges.py'))=='4ec35ce31a287408076d26358d3a56f1bf3681c300a469d95ebae77b345ea82c'
    def unchanged():
        assert all(digest(OUT/'blind'/k)==v for k,v in prev['cache'].items())
    unchanged()
    prepare(*p.inputs())
    unchanged()
    assert read(OUT/'boundary_result.json')['source']==TARGET
    pin(OUT/'recovery_seal.json',dict(recovery=digest(meta),boundary=digest(OUT/'boundary_result.json'),seal=digest(OUT/'sealed.json')))
    p.assess(OUT,p.state)
    p.state('completed',200)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(13)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:resume()
            except Exception:
                p.state('attention_required')
                raise

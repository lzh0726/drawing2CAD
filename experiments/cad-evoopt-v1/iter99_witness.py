"""Dev60. Register reference-free witnesses from other Stage A branches and voxelize the programs."""
import base64,fcntl,os,sys,zlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from bench_manifest import RUN,MAN,lines,read,digest,write
from iter2_joint import pin,sha
import iter33_measure as m
import iter72_audit as tracker

OUT=m.I/'witness_dev'
CACHE=Path('/data/lzh/cache/evoopt_witness_dev')
STAGE=RUN/'bench/base/A'
BOX=Path('witness_sandbox_99').resolve()
SOURCE='c6bd749f3e74c29ebee1e569d49471b5f9933bd6b7beaf7669c57a99e7c7f8c3'
N=(64,96)

GRID="""
    import zlib,base64
    cap=capture(pred)
    v=cap[1]
    lo,hi=v.min(0),v.max(0)
    length=float(max(hi-lo))
    poly,b,vol=place(cap,length,(hi+lo)*.5,np.eye(3),np.zeros(3))
    out={}
    for n in (64,96):
        p=1./n
        a,l,h=raster(poly,b,p,np.full(3,.5*p-.5))
        cube=np.zeros((n,n,n),np.uint8)
        start,end=np.maximum(l,0),np.minimum(h+1,n)
        def region(u,v):return tuple(slice(i,j) for i,j in zip(u[::-1],v[::-1]))
        cube[region(start,end)]=a[region(start-l,end-l)]
        count=int(cube.sum())
        buf=np.packbits(cube).tobytes()
        out[str(n)]=dict(count=count,volume_ratio=count/(n**3*vol),
            bits=base64.b64encode(zlib.compress(buf)).decode('ascii'))
    return dict(grids=out,edges=cap[2]['open_or_nonmanifold_edges'])
"""


def install():
    src=tracker.BOX/'cad_worker_a6000.py'
    bridge=tracker.BOX/'cad_worker_bridge.py'
    assert digest(src)=='b50053ac8a849dc3723dcd81db74a9eab8cabf15af0a3a1485fb9987075ee36c'
    assert digest(bridge)=='5ca653c714fa408e82fc18fa7fbb3f9a8b75df7a72bd4c296c810ac551617681'
    s=src.read_text()
    assert BOX==Path('/data/lzh/cad_evoopt_v1/witness_sandbox_99')
    begin=s.index('def voxel_measure(')
    end=s.index('    def evaluate(pstate',begin)
    marker='            report = describe(shape)\n'
    assert s.count(marker)==1
    s=s[:begin]+s[begin:end].replace('voxel_measure(pred, truth, cq)','observe(pred, cq)')+GRID+'\n'+s[s.index('def main():',end):]
    s=s.replace(marker,marker+'            if solid_count==1 and report["valid"]:report["occupancy"]=observe(shape,cq)\n')
    compile(s,src.name,'exec')
    write(BOX/src.name,s.encode(),immutable=True)
    write(BOX/bridge.name,bridge.read_bytes(),immutable=True)
    sys.path.insert(0,str(BOX))
    import cad_worker_bridge as worker
    assert Path(worker.__file__).resolve().parent==BOX
    return worker


def decode(x,n):
    v=x['grids'][str(n)]
    a=np.frombuffer(zlib.decompress(base64.b64decode(v['bits'],validate=True)),dtype=np.uint8)
    assert len(a)==n**3//8 and np.unpackbits(a).sum()==v['count'] and np.isfinite(v['volume_ratio'])
    return a


def measure(w,code):
    try:
        out=w.sandbox_run(dict(exec_render=True,code=code,render_views=False,cand_timeout=90),timeout=140)
    except w.OCCTCandidateError:
        return None
    if not out.get('ok') or not out['report']['valid_single']:return None
    a=out['report']['occupancy']
    for n in N:decode(a,n)
    return a


def smoke(w):
    code="import cadquery as cq\nresult=cq.Workplane('XY').box"
    a=measure(w,code+'(4,2,1)')
    b=measure(w,code+'(8,4,2).translate((31,7,-2))')
    for n in N:
        grid=np.unpackbits(decode(a,n)).reshape((n,n,n))
        assert np.array_equal(decode(a,n),decode(b,n))
        assert grid.sum()==n**3//8
        assert np.all(grid[n*3//8:n*5//8,n//4:3*n//4,:])


def plan():
    assert digest(m.OUT/'report.json')==SOURCE and digest(m.OUT/'sealed.json')==read(m.OUT/'report.json')['seal']
    assert digest(STAGE/'sealed.json')=='a4675a176aa07b01ed54e0cb3d82ecaf06fd30efd243caa0b12b1d37ac995382'
    assert digest(STAGE.parent/'blind_protocol.json')=='a2e000c2ee66424c76eb20c1ea6a2a1d040d16c587cdb4474316dfdbf0cd1633'
    raw=read(m.OUT/'sealed.json')
    work,groups,*_=m.inputs()
    assert groups==raw['groups'] and set(groups)=={x['id'] for x in lines(MAN/'image_dev.jsonl')}
    tasks={}
    plans={}
    for i,g in groups.items():
        old=g['winner']
        current=raw['values'][g['keys'][old]]
        available={}
        for k,h in sorted(g['keys'].items()):
            v=raw['values'][h]
            if abs(v['geo'][0]-current['geo'][0])<.20 and v['reg']>=current['reg']-.025:
                assert v['ok'] and sha(work[h][1])==h and work[h][0]==i
                available[k]=h
        assert old in available
        seal=read(RUN/'diagnostics/dev_k6/sealed'/(i+'.json'))
        parent=STAGE/i/'winning.json'
        used={sha(b['code']) for b in read(parent)['branches']}
        independent={}
        for k in range(6):
            f=STAGE/i/f'a{k}.json'
            assert digest(f)==seal['hashes'][k]
            r=read(f)
            if not r['valid_single']:continue
            h=sha(r['code'])
            if h not in used and h not in g['keys'].values():independent[h]=r['code']
        if len(set(available.values()))>1 and len(independent)>=2:
            tasks.update({h:work[h][1] for h in available.values()})
            tasks.update(independent)
        plans[i]=dict(old=old,eligible=available,witnesses=sorted(independent),stage_inputs=seal['hashes'],parents=digest(parent))
    assert len(plans)==60 and all(sha(code)==h for h,code in tasks.items())
    return plans,tasks


def run():
    tracker.state('verify')
    w=install()
    smoke(w)
    plans,tasks=plan()
    pin(OUT/'protocol.json',dict(scope='Dev60. No selecting by STEP. Allow fill difference <.20 and registration drop <=.025.',
        choice='Only complete candidates. Exclude A parents and identical programs. Compare shape to at least two other A programs. Discard near-duplicate witnesses above .98. Require both resolutions and >=2/3 support, mean improvement >=.04 at each.',
        controls='Same decision on diagonal silhouettes and on witnesses cyclically drawn from other eligible Dev60 tasks.',
        gate='Full mean Norm delta >=.010 with lower95 >0. No loss in Raw, Scale or single. No timeouts. Beat both controls.',
        source=SOURCE,script=digest(Path(__file__)),worker=digest(BOX/'cad_worker_a6000.py'),plans=plans,hashes=sorted(tasks)))
    def one(h):
        dst=CACHE/(h+'.json')
        if not dst.exists():
            v=measure(w,tasks[h])
            pin(dst,dict(code=h,protocol=digest(OUT/'protocol.json'),observed=v))
        z=read(dst)
        assert z['code']==h and z['protocol']==digest(OUT/'protocol.json')
        return h,(digest(dst) if z['observed'] else None)
    tracker.state('measuring')
    files={}
    with ThreadPoolExecutor(6) as pool:
        for h,v in pool.map(one,sorted(tasks)):
            files[h]=v
            if len(files)%10==0:tracker.state('measuring',len(files))
    pin(OUT/'sealed.json',dict(files=files,protocol=digest(OUT/'protocol.json')))
    pin(OUT/'report.json',dict(status='completed',n=len(plans),count=len(files),usable=sum(bool(t) for t in files.values()),
        seal=digest(OUT/'sealed.json'),protocol=digest(OUT/'protocol.json')))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(15)
    tracker.OUT=OUT
    for root in (OUT,CACHE):
        assert root.resolve()==root
        root.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                run()
                tracker.state('completed',60)
            except Exception:
                tracker.state('attention_required')
                raise

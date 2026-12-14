"""Check all large raw-IoU moves from the sealed 96-training-case replay using two grids."""
import os,sys,fcntl,base64
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from bench_manifest import RUN,digest,read
from iter2_joint import pin,sha,NORM,RAW,SCALE
from iter5_voxel import population
from iter72_audit import BOX
import iter72_audit as prior

SRC=RUN/'iteration2/stretch_physical'
OUT=SRC.parent/'stretch_audit'
prior.OUT=OUT
state=prior.state


def prepare():
    assert digest(SRC/'report.json')=='29af3f06e3c7696a88789389187a30a75a52725cb069b8688426d8f37faaa3b3'
    prev=read(SRC/'report.json')
    assert prev['timeouts']==0 and prev['status']=='completed'
    for file,key in [('sealed','seal'),('paired','pairs'),('protocol','protocol')]:
        assert digest(SRC/(file+'.json'))==prev[key]
    items,training,_=population()
    paired=read(SRC/'paired.json')
    cases=read(SRC/'protocol.json')['sample']
    lock=read(SRC/'sealed.json')
    assert len(cases)==len(paired)==len(lock['rows'])==96
    tasks=[]
    for k,row in enumerate(paired):
        if abs(row['final'][RAW]-row['cut'][RAW])<=.10:continue
        q=cases[k]['q']
        assert q in training
        ref=items[q]
        path=Path(ref['step_path']).resolve()
        assert path.is_relative_to(Path('/data/lzh')) and 'holdout' not in path.parts and digest(path)==ref['step_sha256']
        src=SRC/'blind'/f'{k:03d}.json'
        assert digest(src)==lock['rows'][k]
        data=read(src)
        assert data['status']=='accepted' and data['k']==k
        for arm in ('cut','final'):
            assert row[arm]['valid_single']
            tasks.append((f'{k:03d}',arm,path,row[arm],data[arm]))
    assert len(tasks)==24 and len({x[0] for x in tasks})==12
    return tasks


def main():
    state('verify')
    assert digest(BOX/'cad_worker_bridge.py')=='5ca653c714fa408e82fc18fa7fbb3f9a8b75df7a72bd4c296c810ac551617681'
    assert digest(BOX/'cad_worker_a6000.py')=='b50053ac8a849dc3723dcd81db74a9eab8cabf15af0a3a1485fb9987075ee36c'
    sys.path.insert(0,str(BOX))
    import cad_worker_bridge as worker
    assert Path(worker.__file__).resolve().parent==BOX
    jobs=prepare()
    pin(OUT/'protocol.json',dict(source=digest(SRC/'report.json'),script=digest(Path(__file__)),
        worker=digest(BOX/'cad_worker_a6000.py'),diagnostic_only=True,
        purpose='All absolute Raw changes above .10 (9 losses, 3 improvements), both arms. Training only, no score replacement.'))
    def one(record):
        i,tag,path,score,code=record
        receipt=OUT/'measurements'/i/(tag+'.json')
        key=sha(code)
        if not receipt.exists():
            raw=worker.sandbox_run(dict(code=code,truth_b64=base64.b64encode(path.read_bytes()).decode()),timeout=600)
            assert raw['valid_single'] and 'voxel' in raw
            pin(receipt,dict(id=i,code=key,truth=digest(path),v=raw['voxel']))
        item=read(receipt)
        assert item['id']==i and key==item['code'] and digest(path)==item['truth']
        x=item['v']
        def mass(k):return x[k]['occt_volume']/x[k]['inertia_scale']**3
        z=x['by_resolution']
        assert set(z)=={'160','256'}
        return dict(case=i[:8],arm=tag,receipt=digest(receipt),
            occt=[score[RAW],score[SCALE],score[NORM]],
            voxel={n:[q['poses']['raw']['iou'],q['poses']['scale']['iou'],q['norm']] for n,q in z.items()},
            open_edges=sum(x[k]['open_or_nonmanifold_edges'] for k in ('pred_mesh','truth_mesh')),
            inertia_volume_ratio=mass('pred_mesh')/mass('truth_mesh'))
    state('evaluate')
    rows=[]
    with ThreadPoolExecutor(3) as pool:
        for x in pool.map(one,jobs):
            rows.append(x)
            state('evaluate',len(rows))
    assert len({r['case'] for r in rows})==12
    pin(OUT/'report.json',dict(n=12,status='completed',protocol=digest(OUT/'protocol.json'),count=len(rows),
        keys=['raw','scale','norm'],details=rows))


if __name__=='__main__':
    assert __debug__ and not os.environ['CUDA_VISIBLE_DEVICES']
    os.umask(0o077)
    os.nice(13)
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                main()
                state('completed',24)
            except Exception:
                state('attention_required')
                raise

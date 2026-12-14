"""Independent geometry audit of all ten changed retrieval choices on Dev60."""
import os,sys,time,fcntl,base64
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import iter69_dev as dev
from iter69_dev import read,lines,digest,MAN,RUN,pin,sha,NORM,SCALE,RAW
from bench_manifest import publish

OUT=dev.m.D/'swap_audit'
FACTOR=dev.m.D/'factorial_dev'
SRC=dev.OUT
BOX=Path('independent_geometry/sandbox').resolve()


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def prepare():
    assert digest(SRC/'report.json')=='82bf7e1b29fddeaf2ab91f43f5d4c1e389d5642cb9d183a33d97092e1b0b4a7c'
    assert digest(FACTOR/'report.json')=='96e03f301b3a63c775235624de24709880aa0fc04a7ef858756d32bd9ff00661'
    assert digest(SRC/'joined.json')==read(SRC/'report.json')['seal']
    for f,h in read(SRC/'joined.json').items():
        assert digest(SRC/(('sealed' if f=='cut' else f)+'.json'))==h
    assert digest(FACTOR/'paired.json')==read(FACTOR/'report.json')['pairs']
    assert digest(FACTOR/'sealed.json')==read(FACTOR/'report.json')['seal']
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={v['id']:v for v in lines(MAN/'bench_refs.jsonl') if v['split']=='dev'}
    choices=read(SRC/'choices.json')
    picked=read(SRC/'picked.json')
    paired=read(FACTOR/'paired.json')
    _,items=dev.inputs()
    assert refs.keys()==paired.keys() and items.keys()==choices.keys()
    todo=[]
    for i,row in choices.items():
        a,b=row['current'],row['winner']
        if a==b:continue
        ref=refs[i]
        path=Path(ref['step_path']).resolve()
        assert path==Path('/data/lzh/rsi/readonly_eval/splits/dev_steps')/(i+'.step') and digest(path)==ref['step_sha256']
        x=items[i]['candidates'][a]
        y=picked[i][1][b]
        assert sha(x['code'])==x['sha'] and sha(y['code'])==y['sha']
        old=read(dev.dev.DEV/'blind'/(i+'.json'))['visual']
        rot=read(dev.dev.POSE/'blind'/(i+'.json'))['candidates']
        for tag,key,v in [('original',a,x),('consensus',b,y)]:
            vis=(rot if key.startswith('extra') else old)[key]
            entry=dict(code=v['code'],reg=vis['reg'],value=vis['value'],turn=v['turn'])
            todo.append((i,tag,path,paired[i][tag],entry))
            folder=FACTOR if tag=='original' else SRC
            p=folder/'blind'/(i+'.json')
            assert digest(p)==read(folder/'sealed.json')['files'][i]
            changed=read(p)['answers'][key]
            if changed['visual_ok']:
                alt='cut' if tag=='original' else 'guarded'
                todo.append((i,alt,path,paired[i][alt],dict(code=changed['code'],turn=v['turn'],
                             reg=vis['reg']+changed['delta_reg'],value=vis['value']+changed['delta_value'])))
    assert len(todo)==22 and len({t[0] for t in todo})==10
    return todo


def main():
    state('verify')
    assert digest(BOX/'cad_worker_bridge.py')=='5ca653c714fa408e82fc18fa7fbb3f9a8b75df7a72bd4c296c810ac551617681'
    assert digest(BOX/'cad_worker_a6000.py')=='b50053ac8a849dc3723dcd81db74a9eab8cabf15af0a3a1485fb9987075ee36c'
    sys.path.insert(0,str(BOX))
    import cad_worker_bridge as worker
    assert Path(worker.__file__).resolve().parent==BOX
    jobs=prepare()
    pin(OUT/'protocol.json',dict(source=digest(FACTOR/'report.json'),script=digest(Path(__file__)),
        worker=digest(BOX/'cad_worker_a6000.py'),diagnostic_only=True,
        purpose='All ten changed Dev60 pairs and their accepted cuts, after locked OCCT. No reselection or replacement of scores.'))
    def one(record):
        i,tag,path,score,v=record
        receipt=OUT/'measurements'/i/(tag+'.json')
        key=sha(v['code'])
        if not receipt.exists():
            raw=worker.sandbox_run(dict(code=v['code'],truth_b64=base64.b64encode(path.read_bytes()).decode()),timeout=600)
            assert raw['valid_single'] and 'voxel' in raw
            pin(receipt,dict(id=i,code=key,truth=digest(path),v=raw['voxel']))
        item=read(receipt)
        assert item['id']==i and key==item['code'] and digest(path)==item['truth']
        x=item['v']
        def mass(k):return x[k]['occt_volume']/x[k]['inertia_scale']**3
        z=x['by_resolution']
        assert set(z)=={'160','256'}
        return dict(case=i[:8],arm=tag,receipt=digest(receipt),view=[v['turn'],v['reg'],v['value']],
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
    assert len({r['case'] for r in rows})==10
    pin(OUT/'report.json',dict(n=10,status='completed',protocol=digest(OUT/'protocol.json'),count=len(rows),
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
                state('completed',22)
            except Exception:
                state('attention_required')
                raise

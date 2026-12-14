"""Dev-only independent check of all cross-family switches and missed opportunities."""
import base64,fcntl,os,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from bench_manifest import MAN,RUN,read,lines,digest
from iter2_joint import pin,sha,NORM,RAW,SCALE
from iter33_rank import m,PRIOR,DEV,GEO,family
import iter72_audit as audit

OUT=m.I/'symmetric_audit'
SRC=m.I/'symmetry_prediction'
SOURCE='741097c18fe487c7118479ae65dc6e8bd69b36f030033905be0c20a88fae0d36'
BOX=audit.BOX


def tasks():
    assert digest(SRC/'report.json')==SOURCE
    r=read(SRC/'report.json')
    assert digest(SRC/'sealed.json')==r['seal'] and digest(SRC/'protocol.json')==r['protocol']
    cfg=read(SRC/'protocol.json')
    assert digest(PRIOR/'report.json')==cfg['prior'] and digest(m.OUT/'report.json')==cfg['source']
    assert digest(DEV/'paired.json')==read(GEO/'report.json')['pairs']
    assert digest(PRIOR/'paired.json')==read(PRIOR/'report.json')['pairs']
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={v['id']:v for v in lines(MAN/'bench_refs.jsonl') if v['split']=='dev'}
    plans=read(SRC/'sealed.json')['plans']
    scores={t['id']:t['metrics'] for t in read(DEV/'paired.json')}
    history=read(PRIOR/'paired.json')
    work,groups,*_=m.inputs()
    assert len(plans)==60 and plans.keys()==refs.keys()==scores.keys()==groups.keys()==history.keys()
    assert digest(m.OUT/'sealed.json')==read(m.OUT/'report.json')['seal']
    assert groups==read(m.OUT/'sealed.json')['groups']
    for i,p in plans.items():
        a=p['before']
        assert groups[i]['winner']==a
        results=scores[i]
        if a=='rotated':results[a]=history[i]['combined']
        assert results[a]==history[i]['combined']
        best=max(p['eligible'],key=lambda k:results[k][NORM])
        chosen=p['choices']['predicted']
        if best==a and chosen==a:continue
        path=Path(refs[i]['step_path']).resolve()
        assert path==Path('/data/lzh/rsi/readonly_eval/splits/dev_steps')/(i+'.step')
        assert digest(path)==refs[i]['step_sha256']
        for arm in dict.fromkeys([a,chosen,best]):
            h=groups[i]['keys'][arm]
            j,code,_=work[h]
            assert i==j and sha(code)==h and results[arm]['valid_single']
            yield i,arm,path,results[arm],code,dict(original=a,selected=chosen,diagnostic=best,source=family(a))


def main():
    audit.state('verify')
    assert digest(BOX/'cad_worker_bridge.py')=='5ca653c714fa408e82fc18fa7fbb3f9a8b75df7a72bd4c296c810ac551617681'
    assert digest(BOX/'cad_worker_a6000.py')=='b50053ac8a849dc3723dcd81db74a9eab8cabf15af0a3a1485fb9987075ee36c'
    sys.path.insert(0,str(BOX))
    import cad_worker_bridge as worker
    assert Path(worker.__file__).resolve().parent==BOX
    jobs=list(tasks())
    assert len(jobs)==28 and len({j[0][:8] for j in jobs})==14
    pin(OUT/'protocol.json',dict(source=SOURCE,program=digest(Path(__file__)),worker=digest(BOX/'cad_worker_a6000.py'),
        population='Dev60 all 3 changed plus all 12 eligible improvements, one overlapping. No score replacement or selection.',
        jobs=[(i,k,sha(c),digest(path)) for i,k,path,_,c,_ in jobs]))
    def one(job):
        i,k,path,score,code,arms=job
        rec=OUT/'measurements'/i/(k+'.json')
        if not rec.exists():
            raw=worker.sandbox_run(dict(code=code,truth_b64=base64.b64encode(path.read_bytes()).decode()),timeout=600)
            assert raw['valid_single'] and 'voxel' in raw
            pin(rec,dict(ref=digest(path),code=sha(code),v=raw['voxel']))
        data=read(rec)
        assert data['ref']==digest(path) and data['code']==sha(code)
        x=data['v']
        assert set(x['by_resolution'])=={'160','256'}
        def volume(k):return x[k]['occt_volume']/x[k]['inertia_scale']**3
        return dict(case=i[:8],arm=k,arms=arms,receipt=digest(rec),official=[score[RAW],score[SCALE],score[NORM]],
            voxel={n:[z['poses']['raw']['iou'],z['poses']['scale']['iou'],z['norm']] for n,z in x['by_resolution'].items()},
            open_edges=sum(x[t]['open_or_nonmanifold_edges'] for t in ('pred_mesh','truth_mesh')),
            volume_ratio=volume('pred_mesh')/volume('truth_mesh'))
    rows=[]
    with ThreadPoolExecutor(3) as workers:
        for item in workers.map(one,jobs):
            rows.append(item)
            audit.state('measure',len(rows))
    pin(OUT/'report.json',dict(n=14,count=len(rows),protocol=digest(OUT/'protocol.json'),status='completed',
        keys=['raw','scale','norm'],details=rows))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(14)
    audit.OUT=OUT
    OUT.mkdir(exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                main()
                audit.state('completed',28)
            except Exception:
                audit.state('attention_required')
                raise

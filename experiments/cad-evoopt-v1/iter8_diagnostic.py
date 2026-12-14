"""Dev-Mine post-selection audit. Query geometry is only used here, never for learning or reranking."""
import fcntl, os, time, hashlib
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from bench_manifest import SIM, read, digest, lines, publish
from iter2_joint import NORM, pin
from iter8_material import SRC, I, OUT as BANK, ix, shape

OUT=I/'material_diagnostic_stable'


def state(phase,**kw):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**kw))


def fetch():
    source=SIM/'phase1_cases.jsonl'
    audit=read(SIM/'split_audit.json')
    assert digest(source)==audit['phase1_cases_sha256'] and digest(ix.PARENT)==audit['pool_candidates_sha256']
    assert audit['status']=='passed' and not any(audit['intersections'].values())
    cases={r['id']:r['step_sha256'] for r in lines(source) if r['split']=='dev_mine'}
    assert len(cases)==200 and set(cases)=={r['id'] for r in read(SRC/'sealed.json')}
    assert not set(cases).intersection(t['id'] for t in lines(ix.PARENT))
    spec=read(BANK/'protocol.json')
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),source=digest(source),seal=digest(SRC/'sealed.json'),
        paired=digest(SRC/'paired.json'),bank=digest(BANK/'protocol.json'),definitions=spec['diagnostics'],
        statistic='best minus selected Norm IoU, all Dev-Mine queries, no reference features in inference'))
    dest=OUT/'diagnostic_only.json'
    if not dest.exists():
        results={}
        for shard in sorted({r['shard'] for r in lines(ix.PARENT)}):
            file=(ix.TRAIN/shard).resolve()
            assert file.is_relative_to(ix.TRAIN/'data/train')
            data=pq.ParquetFile(file)
            for k in range(data.num_row_groups):
                ids=data.read_row_group(k,columns=['uuid'],use_threads=False).column(0).to_pylist()
                hits=[(j,v) for j,v in enumerate(ids) if v in cases]
                if not hits:continue
                geo=data.read_row_group(k,columns=['stl_file','step_file'],use_threads=False)
                for j,sid in hits:
                    assert sid not in results
                    assert hashlib.sha256(geo.column(1)[j].as_py()).hexdigest()==cases[sid]
                    results[sid]=shape(geo.column(0)[j].as_py())
            state('diagnostic_shape',n=len(results))
        assert set(cases)==set(results)
        pin(dest,results)
    return read(dest)


def compare(targets):
    meta=read(BANK/'report.json')
    if not meta['passed']:
        state('shape_check_failed')
        return
    assert digest(BANK/'retrieved.json')==meta['retrieved']
    assert digest(SRC/'admitted.json')==read(BANK/'protocol.json')['sources'][1]
    candidates=read(BANK/'retrieved.json')
    near=read(SRC/'admitted.json')['neighbors']
    paired=read(SRC/'paired.json')
    assert read(I/'spatial_breakdown/report.json')['paired']==digest(SRC/'paired.json')
    assert set(targets)==set(paired)==set(near) and not set(targets).intersection(candidates)
    xs=[]
    for row in read(SRC/'sealed.json'):
        sid=row['id']
        file=SRC/'blind'/(sid+'.json')
        assert digest(file)==row['sha']
        plan=read(file)
        if targets[sid] is None:continue
        geo=[candidates[t['id']] for t in near[sid]]
        valid=[g for g,r in zip(geo,plan['candidates']) if r['ok']]
        if None in valid:continue
        truth=targets[sid]
        sel=geo[plan['arms']['value']]
        scores=paired[sid]
        old=scores['value'][NORM]
        top=scores['oracle'][NORM]
        span=np.ptp([g[0] for g in valid])
        xs.append([old,top,top-old,truth[0],truth[1],truth[3],span,abs(sel[0]-truth[0]),sel[0]-truth[0]])
    y=np.array(xs)
    assert len(y)>=190 and (y[:,2]>=-1.e-7).all()
    def stats(a):
        return dict(n=len(a),selected=float(a[:,0].mean()),upper=float(a[:,1].mean()),
            regret=float(a[:,2].mean()),severe=int((a[:,2]>=.10).sum()),
            cost=float(a[:,2].sum()),mean_fill_error=float(a[:,7].mean()),
            underfill=int((a[:,8]<-.20).sum()),overfill=int((a[:,8]>.20).sum()))
    def compare_groups(mask):
        pos,neg=y[mask],y[~mask]
        rng=np.random.default_rng(42)
        def boot(v):return rng.choice(v[:,2],(10000,len(v))).mean(1)
        return dict(yes=stats(pos),no=stats(neg),regret_delta=float(pos[:,2].mean()-neg[:,2].mean()),
             ci95=np.quantile(boot(pos)-boot(neg),[.025,.975]).tolist())
    groups={'low_fill':y[:,3]<=.30,'flat_envelope':y[:,4]<=.1,'low_relative_volume_area':y[:,5]<=.30,
            'candidate_fill_spread':y[:,6]>=.20}
    summary={k:compare_groups(v) for k,v in groups.items() if 0<v.sum()<len(y)}
    overall=read(SRC/'report.json')['methods']
    publish(OUT/'report.json',dict(n=200,unavailable=200-len(y),complete_cases=stats(y),by_group=summary,
      all200={k:overall[k]['mean'][NORM] for k in ('value','oracle')},
      protocol=digest(OUT/'protocol.json'),shape=digest(OUT/'diagnostic_only.json'),source=digest(BANK/'report.json')))
    state('completed')


if __name__=='__main__':
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').is_file():
            try:
                state('prepare')
                x=fetch()
                state('await_bank',n=len(x))
                with (BANK/'lock').open('r') as f:
                    fcntl.flock(f,fcntl.LOCK_SH)
                    assert read(BANK/'state.json')['phase']=='completed'
                compare(x)
            except Exception:
                state('attention_required')
                raise

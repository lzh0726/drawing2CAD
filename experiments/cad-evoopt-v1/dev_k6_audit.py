"""Read-only Dev-Evolve diagnostic. Seal choices before scoring and never write into bench/."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter
import base64
import json
import os
import sys
import numpy as np
from bench_manifest import RUN, MAN, read, lines, write, publish, digest
from evo_search import pick, rank_key
from vista_judge import describe

ARM=RUN/'bench/base'
OUT=RUN/'diagnostics/dev_k6'
NORM='iou_paper_normalized'


def decisions(records,tau):
    valid=[k for k,c in enumerate(records) if c['valid_single']]
    out=dict(k0_after_repair=0, silhouette=None, v2=None, consensus=None, close_tie=None)
    if not valid:
        return out, []
    v=pick(records,tau)[0]
    j=next(k for k in valid if records[k] is v)
    top=max(valid,key=lambda i:records[i]['sil'])
    band=[k for k in valid if records[k]['sil']>=records[top]['sil']-tau]
    out.update(v2=j,silhouette=top)
    # Average agreement with the other rendered masks. This proxy uses no 3D references.
    masks=np.stack([[describe(path)[0] for path in records[i]['rendered']] for i in valid])
    assert masks.shape==(len(valid),8,128,128)
    agreement={}
    for i in band:
        own=masks[valid.index(i)]
        overlap=np.sum(masks&own,axis=(2,3))/np.sum(masks|own,axis=(2,3))
        agreement[i]=float(overlap.mean())
    def medoid(indices):
        return min(indices,key=lambda i:(-agreement[i],*rank_key(records[i])))
    out.update(consensus=medoid(band),close_tie=medoid([k for k in band if records[k]['judge_score']>=v['judge_score']-.01]))
    return out, band


def seal():
    ids=[x['id'] for x in lines(MAN/'image_dev.jsonl')]
    assert len(set(ids))==len(ids)==60
    assert digest(MAN/'bench.jsonl')==read(ARM/'blind_protocol.json')['manifest']
    assert ids==[x['id'] for x in lines(MAN/'bench.jsonl')[:60]]
    release=RUN/'stage0_judge_release.json'
    assert digest(release)==read(ARM/'blind_protocol.json')['weights']
    tau=read(release)['tau_sil']
    done=[]
    for sid in ids:
        paths=[ARM/'A'/sid/f'a{k}.json' for k in range(6)]
        if not all(f.is_file() for f in paths): continue
        records=[read(f) for f in paths]
        choice,band=decisions(records,tau)
        row=dict(id=sid,hashes=[digest(f) for f in paths],choice=choice,band=band,
                 protocol_sha256=digest(ARM/'blind_protocol.json'),script_sha256=digest(Path(__file__)))
        write(OUT/'sealed'/(sid+'.json'),json.dumps(row,sort_keys=True).encode(),immutable=True)
        done.append(row)
    return done


def main():
    os.umask(0o077)
    entries=seal()
    if not entries: return
    print('sealed cases',len(entries),flush=True)
    sys.path.append('/data/lzh/sim_sft_v1')
    import phase1 as p1
    refs={x['id']:x for x in lines(MAN/'bench_refs.jsonl') if x['split']=='dev'}
    assert len(refs)==60 and all(x['id'] in refs for x in entries)
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    scorer=''.join(digest(p1.LEGACY/k) for k in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    def case(row):
        sid=row['id']
        ref=refs[sid]
        step=Path(ref['step_path'])
        assert step.resolve()==Path('/data/lzh/rsi/readonly_eval/splits/dev_steps')/(sid+'.step')
        assert digest(step)==ref['step_sha256']
        truth=base64.b64encode(step.read_bytes()).decode()
        values=[]
        for k,sha in enumerate(row['hashes']):
            f=ARM/'A'/sid/f'a{k}.json'
            assert digest(f)==sha
            c=read(f)
            if not c['valid_single']:
                values.append(0.)
                continue
            cache=OUT/'occt'/sid/(sha+'.json')
            if cache.exists():
                result=read(cache)
                assert result['scorer']==scorer and result['ref']==ref['step_sha256']
            else:
                text='```python\n'+c['code']+'\n```'
                m=p1.transport.metric(p1.runtime,p1.bridge,text,truth)
                if m.get('status')=='scoring_timeout':
                    raise RuntimeError('Unresolved OCCT timeout in dev diagnostic '+sid)
                result=dict(scorer=scorer,ref=ref['step_sha256'],valid_single=m['valid_single'],iou=m[NORM])
                publish(cache,result)
            values.append(result['iou'] if result['valid_single'] else 0.)
        selected={name:values[i] if i is not None else 0. for name,i in row['choice'].items()}
        best=max(values)
        inside=max([values[i] for i in row['band']],default=0.)
        return dict(id=sid,values=values,choice=row['choice'],band_size=len(row['band']),
                    metrics=dict(**selected,oracle_all=best,oracle_inside=inside))
    with ThreadPoolExecutor(max_workers=6) as pool:
        cases=list(pool.map(case,entries))
    means={k:float(np.mean([c['metrics'][k] for c in cases])) for k in cases[0]['metrics']}
    report=dict(n=len(cases),total=60,split='Dev-Evolve only',stage='A',all_complete=len(cases)==60,
                scope='Only cases with all six complete at snapshot. Incomplete cohorts favor fast cases. Non-single candidates count as zero.',
                method='Test two shadow medoids over eight rendered silhouettes. Both restricted to v2 band. close_tie additionally allows a J gap of at most 0.01.',
                means=means,band_counts=dict(Counter(c['band_size'] for c in cases)),cases=cases)
    publish(OUT/f"report_{len(cases):02d}.json",report)
    print('n',len(cases),'means',means,flush=True)


if __name__=='__main__':
    main()

"""Independent dev check: bind cache inputs and forbid highly similar training neighbors without dropping cases."""
import base64
import fcntl
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import numpy as np
from bench_manifest import RUN, MAN, digest, read, lines, publish
from iter2_joint import pin, BASE, sha, NORM, FIELDS
from iter2_bank import select, OUT as BANK
from iter2_library import training_code, ix

I=RUN/'iteration2'
ROOT=I/'sensitivity'
D=BANK/'dev'


def bind():
    q=lines(MAN/'image_dev.jsonl')
    assert digest(MAN/'bench.jsonl')==read(RUN/'manifest_audit.json')['blind_manifest']
    assert all(r in lines(MAN/'bench.jsonl') for r in q)
    base={r['id']:r for r in read(BASE/'C/sealed.json')['rows']}
    joint={r['id']:r for r in read(I/'joint_after_B/dev/sealed.json')}
    nearest=read(D/'admitted.json')['neighbors']
    sealed={r['id']:r['sha'] for r in read(D/'sealed.json')}
    old={r['id']:r for r in read(I/'transfer/sealed.json')}
    assert len(q)==len(sealed)==60
    data={}
    for item in q:
        sid=item['id']
        p=D/'blind'/(sid+'.json')
        assert digest(p)==sealed[sid]
        b=read(p)
        ids=nearest[sid]
        name=I/'joint_after_B/dev/blind'/(sid+'.json')
        assert digest(name)==joint[sid]['sha']
        assert b['codes']['base']==base[sid]['code'] and b['codes']['joint']==read(name)['code']
        assert all(sha(v)==b['visual'][k]['sha'] for k,v in b['codes'].items())
        rgb=ix.query(item)[1]
        assert all(a['key']!=rgb and training_code(a)==b['codes'][f'neighbor{k}'] for k,a in enumerate(ids))
        keys=['joint']+[f'neighbor{k}' for k in range(len(ids))]
        assert select(b['visual'],keys)==b['three']
        reduced=['joint']+[f'neighbor{k}' for k,a in enumerate(ids) if a['sim']<.95]
        data[sid]=dict(rgb=rgb,neighbors=ids,blind_hash=sealed[sid],selected=b['three'],
            no_near=select(b['visual'],reduced),no_library=select(b['visual'],['joint']),
            old=old[sid]['analog'],codes={k:sha(v) for k,v in b['codes'].items()})
    pin(ROOT/'predictions.json',data)
    return data


def verify(rows):
    from score_stage import p1
    assert read(ROOT/'predictions.json')==rows
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    refs={r['id']:r for r in lines(MAN/'bench_refs.jsonl') if r['split']=='dev'}
    fp=''.join(digest(p1.LEGACY/q) for q in ('cad_worker_a6000.py','cad_worker_bridge.py','p0_vllm_holdout.py'))
    assert fp==read(BASE/'metrics/C.json')['scoring_implementation']
    def check(sid):
        data=rows[sid]
        r=refs[sid]
        suspects=[k for k,z in enumerate(data['neighbors']) if z['id']==data['old']]
        if not suspects:return None
        code=training_code(data['neighbors'][suspects[0]])
        ref=Path(r['step_path'])
        assert digest(ref)==r['step_sha256']
        key=sha(fp+r['step_sha256']+code)
        path=ROOT/'replayed'/(key+'.json')
        if not path.exists():
            m=p1.transport.metric(p1.runtime,p1.bridge,'```python\n'+code+'\n```',base64.b64encode(ref.read_bytes()).decode())
            pin(path,dict(**{k:m[k] for k in FIELDS},timeout=m.get('status')=='scoring_timeout'))
        new=read(path)
        old=read(I/'transfer/scores'/(sid+'.json'))
        return max(abs(old[k]-new[k]) for k in FIELDS)
    with ThreadPoolExecutor(max_workers=8) as ex:
        errors=[v for v in ex.map(check,rows) if v is not None]
    same=sum(digest(ix.CACHE/'neighbors'/n['id']/'train.step')==refs[sid]['step_sha256'] for sid,r in rows.items() for n in r['neighbors'])
    pin(ROOT/'receipt.json',dict(sealed=digest(ROOT/'predictions.json'),max_abs_error=max(errors,default=0),
        pairs_replayed=len(errors),identical_steps=same,eligible=sum(len(r['neighbors']) for r in rows.values()),
        high_similarity_cases=sum(any(a['sim']>=.95 for a in r['neighbors']) for r in rows.values())))
    if (D/'paired.json').exists():report(rows)


def report(rows):
    scores={x['id']:x['metrics'] for x in read(D/'paired.json')}
    assert set(scores)==set(rows) and read(D/'report.json')['seal']==digest(D/'sealed.json')
    ids=sorted(scores)
    boot=np.random.default_rng(42).integers(60,size=(10000,60))
    means={}
    for arm in ['base','no_library','no_near','selected']:
        vals=[scores[i][rows[i].get(arm,'base')] for i in ids]
        delta=np.array([v[NORM]-scores[i]['base'][NORM] for i,v in zip(ids,vals)])
        means[arm]=dict(norm=float(np.mean([v[NORM] for v in vals])),raw=float(np.mean([v['iou_raw'] for v in vals])),
                        delta=float(delta.mean()),ci95=np.quantile(delta[boot].mean(1),[.025,.975]).tolist(),
                        gain=int(sum(delta>1e-6)),hurt=int(sum(delta< -1e-6)),
                        used_train=sum(rows[i].get(arm,'base').startswith('neighbor') for i in ids))
    publish(ROOT/'report.json',dict(n=60,threshold=.95,methods=means,check=read(ROOT/'receipt.json')))


if __name__=='__main__':
    os.umask(0o077)
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify(bind())

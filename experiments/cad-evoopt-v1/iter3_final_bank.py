"""One frozen test500 run; no target geometry or scores before locking all predictions."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import fcntl
import os
import subprocess
import sys
import time
import re

from bench_manifest import RUN, SIM, read, lines, publish, digest
from iter2_joint import pin, sha, NORM
from iter2_bank import OUT as BANK, GATE, visual, select
from iter2_library import admit, training_code, ix
from iter2_rank import cp
from evo_search import Search
from joint_c import tune

F=RUN/'final500_abc'
O=RUN/'iteration2/final500_bank80'
R=RUN/'stage0_judge_release.json'


def freeze():
    protocol=read(BANK/'protocol.json')
    assert protocol['gate']==GATE
    for k,v in protocol['inputs'].items():
        assert digest(Path(k))==v
    assert protocol['parent']==digest(ix.PARENT) and protocol['bank']==digest(ix.ROOT/'index.json')
    split=read(SIM/'split_audit.json')
    assert split['status']=='passed' and not any(split['intersections'].values())
    assert split['pool_candidates_sha256']==protocol['parent']
    manifests={}
    for s in ('dev','val'):
        folder=BANK/s
        r=read(folder/'report.json')
        assert r['split']==s and r['n']==60 and r['pass_gate'] and r['seal']==digest(folder/'sealed.json')
        assert r['protocol']==digest(BANK/'protocol.json')
        new,old=r['methods']['three'],r['methods']['base']
        assert new['mean'][NORM]-old['mean'][NORM]>=GATE['min_gain'] and new['timeouts']==0
        assert new['mean']['valid_single']==1 and all(new['mean'][k]>=old['mean'][k] for k in ['iou_raw','iou_scale_aligned'])
        manifests[s]=digest(folder/'report.json')
    assert read(BANK/'state.json')['phase']=='passed_review_required'
    return manifests


def choose(d):
    # The development cases had valid C. Define a deterministic fallback for any failed C.
    valid=[k for k in d if d[k]['ok']]
    if d['base']['ok']:return select(d,[k for k in valid if k!='base'])
    return max(valid,key=lambda k:d[k]['value']) if valid else 'base'


def run():
    controls=freeze()
    assert O.resolve()==O and F.resolve()==F and O!=F
    prior=read(F/'protocol.json')
    assert prior['n']==500 and prior['metric']==NORM and prior['model']=='qwen4-35b' and prior['lora'] is False
    assert prior['topology']=='A_mtp' and digest(R)==prior['policy']
    assert prior['images_sha256']==digest(F/'images.jsonl')
    data=lines(F/'images.jsonl')
    ids={r['id'] for r in data}
    assert len(data)==len(ids)==500 and all(re.fullmatch('[A-Za-z0-9_-]+',i) for i in ids)
    assert not ids.intersection(r['id'] for r in lines(ix.PARENT))
    sources={}
    for k in ('B','C'):
        prior_stage=read(F/k/'sealed.json')
        assert prior_stage['stage']==k and prior_stage['model']==prior['model']
        src={r['id']:r for r in prior_stage['rows']}
        assert len(prior_stage['rows'])==500 and set(src)==ids
        sources[k]=src
    def images(r):
        assert set(r)=={'id','images'} and len(r['images'])==8
        for k,p in enumerate(r['images']):
            assert Path(p).resolve()==F/'views'/f"{r['id']}_{k}.png"
        return [digest(Path(p)) for p in r['images']]
    image_hashes={r['id']:images(r) for r in data}
    pin(O/'view_lock.json',image_hashes)
    code_files=['iter3_final_bank.py','iter3_final_score.py','iter2_bank.py','evo_search.py','score_final500.py',
                'compare_final500.py','iter2_rank.py','vista_judge.py','judge_v2.py','evo_geometry.py']
    pin(O/'protocol.json',dict(n=500,metric=NORM,threshold=.70,lora=False,model=prior['model'],topology='A_mtp',
        references_after_seal=True,source_protocol_sha256=digest(F/'protocol.json'),refs_sha256=prior['refs_sha256'],
        old_seal_sha256=digest(F/'C/sealed.json'),start_sha256=digest(F/'B/sealed.json'),controls=controls,
        bank=digest(BANK/'protocol.json'),views=digest(O/'view_lock.json'),policy=prior['policy'],
        scripts={p:digest(Path(p)) for p in code_files},fallback='if C fails choose highest valid registered score; if none, keep C',
        variant='frozen ABC plus joint and up to three disjoint train-library programs; exclude identical RGB'))
    state('shortlist')
    if not (O/'admitted.json').exists():admit(data,O)
    admitted=read(O/'admitted.json')
    choices=admitted['neighbors']
    assert set(choices)==ids and all(len(t)<=3 for t in choices.values())
    keys={r['id']:ix.query(r)[1] for r in data}
    assert not set(keys.values()).intersection(a['key'] for peers in choices.values() for a in peers)
    assert not ids.intersection(a['id'] for peers in choices.values() for a in peers)
    pin(O/'library_lock.json',dict(admitted=digest(O/'admitted.json'),shortlist=digest(O/'shortlist.json'),
                                    protocol=digest(O/'protocol.json'),rgb=keys))
    judge=read(R)
    search=Search(SimpleNamespace(model=prior['model'],run=O),judge['weights'],judge['tau_sil'])
    search.render_cache=search.render_cache/'frozen_final_bank80'
    bridge=cp.sandbox()

    def one(item):
        sid=item['id']
        b=sources['B'][sid]
        c=sources['C'][sid]
        path=O/'blind'/(sid+'.json')
        src=F/'B'/sid/'winning.json'
        w=read(src)
        assert w['winner']['id']==sid and w['winner']['code']==b['code']
        binding=dict(views=keys[sid],initial=digest(src),original=sha(c['code'] or ''),plan=digest(O/'library_lock.json'))
        if not path.exists():
            variants={'base':c['code'] or ''}
            trials=[]
            if b['valid_single']:
                win,trials=tune(search,item,w['winner'],w['sil_floor'])
                assert win['valid_single'] and len(trials)<=32
                variants['joint']=win['code']
            variants.update({f'neighbor{i}':training_code(p) for i,p in enumerate(choices[sid])})
            scores={k:visual(bridge,item,v) if v else dict(ok=False,sha=sha('')) for k,v in variants.items()}
            if c['valid_single'] and not scores['base']['ok']:
                raise ValueError('Could not reproduce sealed valid C')
            if 'joint' in variants and not scores['joint']['ok']:
                raise ValueError('Could not reproduce joint candidate')
            pin(path,dict(id=sid,bind=binding,variants=variants,scores=scores,trials=trials,chosen=choose(scores)))
        result=read(path)
        assert result['id']==sid and result['bind']==binding and result['variants']['base']==(c['code'] or '')
        expected=['base']+(['joint'] if b['valid_single'] else [])+[f'neighbor{k}' for k in range(len(choices[sid]))]
        assert set(expected)==set(result['variants'])==set(result['scores'])
        for i,t in enumerate(choices[sid]):
            assert training_code(t)==result['variants'][f'neighbor{i}']
        scores={k:result['scores'][k] for k in expected}
        assert all(scores[k]['sha']==sha(result['variants'][k]) for k in expected)
        winner=choose(scores)
        assert winner==result['chosen']
        return dict(id=sid,arm=winner,code=result['variants'][winner],valid_single=scores[winner]['ok'],
                    total_prompt_tokens=c['total_prompt_tokens'],total_completion_tokens=c['total_completion_tokens'],
                    any_truncated=c['any_truncated'],truncated=bool({'base':c,'joint':b}.get(winner,{}).get('truncated')),
                    blind_sha256=digest(path))

    state('blind_prediction')
    with ThreadPoolExecutor(max_workers=18) as pool:
        rows=list(pool.map(one,data))
    assert len(rows)==len(ids) and ids=={r['id'] for r in rows}
    assert controls==freeze() and image_hashes=={r['id']:images(r) for r in data}
    assert all(digest(Path(k))==v for k,v in read(O/'protocol.json')['scripts'].items())
    pin(O/'C/sealed.json',dict(model=prior['model'],stage='C',rows=rows))
    pin(O/'prediction_lock.json',dict(sealed_sha256=digest(O/'C/sealed.json'),protocol_sha256=digest(O/'protocol.json'),
               views=digest(O/'view_lock.json'),library=digest(O/'library_lock.json')))
    state('score')
    subprocess.run([sys.executable,'-B',str(Path('iter3_final_score.py').resolve())],check=True)
    completed=read(O/'summary.json')
    assert completed['status']=='completed' and completed['n']==500
    state('completed',summary=digest(O/'summary.json'),target=completed['reached_0p70'])


def state(phase,**extra):
    publish(O/'state.json',dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],
            phase=phase,at=time.time(),**extra))


if __name__=='__main__':
    os.umask(0o077)
    freeze()
    O.mkdir(exist_ok=True,parents=True)
    with (O/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (O/'summary.json').exists():
            try:run()
            except Exception as e:
                state('attention_required',reason=type(e).__name__)
                raise

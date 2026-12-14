"""Read-only verification of both fixed test500 runs. Only identifiers and metrics leave the host."""
import ast
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from statistics import mean

import numpy as np

import iter107_fixed as model
import iter107_score as compare
import iter111_audit as system
import score_final500 as occt
from bench_manifest import digest, read, lines
from compare_final500 import METRICS, NORM, index

D = model.O
PROTOCOL = '2e7fd743e4b9fea1fe97d4d14ae7a20da115ff72e0e85eb975b5827974ae023f'
SEAL = '0a0b029335f39d63734edc0e3e4225428472fef41fc5738d90b8b352319c1262'
OTHER = '09c68d2cd080ae19be6749805240c1f7fe37cbb9dc5ade8d8baaf6b54135a05d'


def inputs():
    assert digest(D/'protocol.json') == PROTOCOL
    cfg = read(D/'protocol.json')
    assert all(digest(Path(__file__).with_name(k)) == h for k,h in cfg['scripts'].items())
    assert cfg['experiment'] == OTHER == digest(system.NEW/'summary.json')
    assert (cfg['model'],cfg['revision'],cfg['weights']) == (model.MODEL,model.REV,model.SHA)
    assert (cfg['samples'],cfg['budget'],cfg['temperature'],cfg['repairs']) == (1,4096,0,0)
    assert digest(D/'C/sealed.json') == SEAL
    assert read(D/'prediction_lock.json') == dict(protocol_sha256=PROTOCOL,sealed_sha256=SEAL)
    pub = read(D/'C/sealed.json')['rows']
    project = read(system.NEW/'C/sealed.json')['rows']
    images = model.rows_from_images()
    assert [r['id'] for r in pub] == [r['id'] for r in project] == [r['id'] for r in images]
    assert len(pub)==len(index(images))==500
    assert {f.stem for f in (D/'responses').glob('*.json')} == index(images).keys()
    for row in pub+project:
        code=row['code']
        extracted=occt.p1.runtime.extract_code('```python\n'+code+'\n```')
        assert extracted.strip()==code.strip()
    bad,empty,fence = 0,0,0
    for x in pub:
        assert x==read(D/'responses'/(x['id']+'.json')) and x['protocol']==PROTOCOL
        assert re.fullmatch('[0-9a-f]{64}',x['response_sha256'])
        assert x['total_prompt_tokens']==584 and 0<=x['total_completion_tokens']<=4096
        assert x['truncated'] == x['any_truncated']
        empty += not x['code'].strip()
        fence += chr(96)*3 in x['code']
        try:
            ast.parse(x['code'])
        except (SyntaxError,ValueError):
            bad += 1
    return cfg,pub,project,dict(n=len(pub),views=8*len(pub),unchanged_programs=len(pub)+len(project),
                                syntax_error=bad,empty=empty,residual_fences=fence)


def paired(x,y):
    d = np.asarray(y)-np.asarray(x)
    draws=np.random.default_rng(42).integers(len(d),size=(10000,len(d)))
    return dict(delta=float(d.mean()),ci95=np.quantile(d[draws].mean(1),[.025,.975]).tolist(),
                gain=int((d>1e-6).sum()),tie=int((abs(d)<=1e-6).sum()),hurt=int((d< -1e-6).sum()))


def audit():
    if not __debug__:
        raise RuntimeError('Checks disabled')
    state=read(D/'state.json')
    assert state['phase']=='completed' and digest(D/'summary.json')==state['summary']
    rpt=read(D/'summary.json')
    assert rpt['status']=='completed' and rpt['n']==500 and rpt['paired_metric']==NORM
    assert (rpt['seed'],rpt['resamples'],rpt['difference'])==(42,10000,'experiment minus public_2b')
    assert rpt['protocol_sha256']==PROTOCOL and rpt['sealed_sha256']==SEAL
    assert system.audit()['summary']==rpt['experiment']==OTHER
    cfg,pub,project,health=inputs()
    assert digest(D/'refs.jsonl')==cfg['refs_sha256']==rpt['refs_sha256']==digest(model.F/'refs.jsonl')==digest(system.NEW/'refs.jsonl')
    refs=index(lines(D/'refs.jsonl'))
    overlap,counts=compare.membership(set(refs),cfg['images_sha256'])
    assert counts.items()<=rpt['overlap'].items()
    p=occt.p1
    fp=''.join(digest(p.LEGACY/k) for k in compare.paired.WORKERS)
    assert all(Path(module.__file__).resolve().parent==p.LEGACY for module in (p.transport,p.bridge))
    assert fp==rpt['scoring_implementation']==read(system.NEW/'summary.json')['scoring_implementation']
    actual={Path(x.__file__).name:digest(Path(x.__file__)) for x in (occt,p,p.runtime,p.transport,p.bridge,occt.p4,p.gate_evaluator)}
    checked={}
    for arm,folder,pred in [('public_2b',D,pub),('experiment',system.NEW,project)]:
        base=rpt['all'][arm]
        rows=compare.paired.verify_scores(folder,index(pred),refs,fp,occt,base)
        assert all(r[NORM]>=max(r['iou_raw'],r['iou_translation_aligned'],r['iou_scale_aligned']) for r in rows.values())
        checked[arm]=rows
        stats=occt.p4.summarize(list(rows.values()))
        assert all(abs(stats[k]-base[k])<1e-10 for k in (*METRICS,'gate_score','valid_single_count','scoring_timeout_count'))
        assert sum(m[NORM]>=.70 for m in rows.values())==base['at_least_0p70_count']
        assert rpt['usage'][arm]==dict(truncated=stats['truncation_count'],avg_generated_tokens=stats['avg_generated_tokens'],
                                     winner_truncated=sum(r['winner_truncated'] for r in rows.values()))
        for key,ids in [('train_overlap',overlap),('outside_train',set(refs)-overlap)]:
            sub=rpt['overlap'][key]
            assert sub['n']==len(ids)
            for m in METRICS:
                assert abs(mean(rows[i][m] for i in ids)-sub[arm][m])<1e-10
    a,b=checked.values()
    delta=rpt['all']['delta']
    for m in (*METRICS,'gate_score'):
        assert abs(rpt['all']['experiment'][m]-rpt['all']['public_2b'][m]-delta[m])<1e-10
    ids=sorted(refs)
    boot=paired([a[i][NORM] for i in ids],[b[i][NORM] for i in ids])
    assert abs(boot['delta']-delta[NORM])<1e-10
    assert np.allclose(boot['ci95'],delta[NORM+'_ci95'],atol=1e-10,rtol=0)
    assert all(boot[k]==delta[k] for k in ('gain','tie','hurt'))
    slices={}
    for key,subset in [('both_single',[i for i in ids if a[i]['valid_single'] and b[i]['valid_single']]),
                       ('public_invalid',[i for i in ids if not a[i]['valid_any']]),
                       ('public_multi',[i for i in ids if a[i]['valid_any'] and not a[i]['valid_single']])]:
        if not subset:continue
        x,y=(mean(g[i][NORM] for i in subset) for g in (a,b))
        slices[key]=dict(n=len(subset),public=x,system=y,contribution=(y-x)*len(subset)/500)
    f=io.StringIO()
    w=csv.writer(f,lineterminator='\n')
    fields=(*METRICS,'generated_tokens','winner_truncated','scoring_timeout')
    w.writerow(['case_id','in_1m_train','system_arm']+[arm+'_'+k for arm in checked for k in fields]+['delta_norm'])
    for r in project:
        i=r['id']
        assert re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]*',i) and re.fullmatch('base|joint|neighbor[0-2]|extra[0-2]',r['arm'])
        w.writerow([i,int(i in overlap),r['arm']]+[int(row[k]) if type(row[k]) is bool else row[k] for row in (a[i],b[i]) for k in fields]+[b[i][NORM]-a[i][NORM]])
    assert digest(D/'summary.json')==state['summary'] and read(D/'state.json')==state
    assert digest(D/'C/sealed.json')==SEAL
    return dict(summary_sha256=state['summary'],csv_sha256=hashlib.sha256(f.getvalue().encode()).hexdigest(),
                inputs=health,summary=rpt,additional_splits=slices,loaded=actual),f.getvalue()


if __name__=='__main__':
    result,table=audit()
    print(json.dumps(result,allow_nan=False))
    print(table,end='')

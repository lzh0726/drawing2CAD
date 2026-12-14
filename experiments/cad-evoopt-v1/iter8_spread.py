"""Candidate-only disagreement at a fixed 20-point threshold. Descriptive analysis after scoring."""
from pathlib import Path
import numpy as np
from bench_manifest import read, digest
from iter8_material import I, SRC, DEV, OUT as BANK, training_code
from iter2_joint import NORM, sha, pin

OUT=I/'material_spread'


def mine():
    pairs=read(SRC/'paired.json')
    assert digest(SRC/'paired.json')==read(I/'spatial_breakdown/report.json')['paired']
    opts=read(SRC/'admitted.json')['neighbors']
    assert digest(SRC/'admitted.json')==read(BANK/'protocol.json')['sources'][1]
    geom=read(BANK/'retrieved.json')
    assert digest(BANK/'retrieved.json')==read(BANK/'report.json')['retrieved']
    rows={}
    for row in read(SRC/'sealed.json'):
        sid=row['id']
        f=SRC/'blind'/(sid+'.json')
        assert digest(f)==row['sha']
        rec=read(f)
        fill=[]
        for j,arm in enumerate(rec['candidates']):
            if not arm['ok']:continue
            item=opts[sid][j]
            g=geom[item['id']]
            if g is not None:
                fill.append(g[0])
                continue
            from score_stage import p1
            code=training_code(item)
            assert sha(code)==arm['sha']
            path=OUT/'recovered'/(arm['sha']+'.json')
            if not path.exists():
                x=p1.bridge.sandbox_run(dict(exec_render=True,code=code,render_views=False,cand_timeout=90),timeout=130)
                assert x['ok'] and x['report']['valid_single']
                q=x['report']
                pin(path,dict(fill=float(q['volume']/np.prod(q['dimensions'])),program=arm['sha']))
            assert read(path)['program']==arm['sha']
            fill.append(read(path)['fill'])
        rows[sid]=[float(np.ptp(fill)),pairs[sid]['value'][NORM],pairs[sid]['oracle'][NORM]]
    assert len(rows)==200
    return rows


def dev():
    geo=I/'fill_candidates/sealed.json'
    assert digest(geo)==read(I/'fill_vote/protocol.json')['measurements']
    assert digest(DEV/'paired.json')==read(I/'dev8_prior_audit/report.json')['paired']
    scores={r['id']:r for r in read(DEV/'paired.json')}
    groups=read(geo)
    three={}
    allarms={}
    for item in read(DEV/'sealed.json'):
        sid=item['id']
        f=DEV/'blind'/(sid+'.json')
        assert digest(f)==item['sha']
        d=read(f)
        valid=[k for k,q in d['visual'].items() if q['ok']]
        neighbours=[k for k in valid if k.startswith('neighbor')]
        assert len(neighbours)>=2 and all(groups[sid][k]['ok'] and groups[sid][k]['sha']==d['visual'][k]['sha'] for k in valid)
        metric=scores[sid]['metrics']
        pick=max(neighbours,key=lambda k:d['visual'][k]['value'])
        assert scores[sid]['arm']==d['three']
        span=float(np.ptp([groups[sid][k]['fill'] for k in neighbours]))
        three[sid]=[span,metric[pick][NORM],max(metric[k][NORM] for k in neighbours)]
        allarms[sid]=[span,metric[d['three']][NORM],max(metric[k][NORM] for k in valid)]
    assert len(three)==len(allarms)==60
    return three,allarms


def stats(rows):
    x=np.array(list(rows.values()))
    cost=x[:,2]-x[:,1]
    assert np.isfinite(x).all() and cost.min()>=-1.e-6
    high=x[:,0]>=.20
    rng=np.random.default_rng(42)
    def summary(mask):
        v=cost[mask]
        return dict(n=len(v),mean=float(v.mean()),severe=int((v>=.10).sum()),total=float(v.sum()))
    def boot(mask):
        v=cost[mask]
        return rng.choice(v,size=(10000,len(v))).mean(1)
    return dict(n=len(x),selected=float(x[:,1].mean()),best=float(x[:,2].mean()),high=summary(high),low=summary(~high),
                share=float(cost[high].sum()/cost.sum()),ci95=np.quantile(boot(high)-boot(~high),[.025,.975]).tolist())


def run():
    pin(OUT/'protocol.json',dict(source=digest(SRC/'sealed.json'),dev=digest(DEV/'sealed.json'),
        script=digest(Path(__file__)),rule='existing candidate spread >=.20; fallback OCCT only for missing library descriptors',
        scope='post-hoc all 200, verify Dev60 among the retrieved only, and with generated arms; threshold unchanged'))
    a=mine()
    b,c=dev()
    pin(OUT/'rows.json',dict(mine=a,neighbors=b,all_dev=c))
    result=dict(mine=stats(a),neighbors=stats(b),all_dev=stats(c),recovered=len(list((OUT/'recovered').glob('*.json'))),
        seal=digest(OUT/'rows.json'),protocol=digest(OUT/'protocol.json'))
    assert abs(result['mine']['selected']-read(SRC/'report.json')['methods']['value']['mean'][NORM])<1.e-10
    assert abs(result['all_dev']['selected']-read(DEV/'report.json')['methods']['three']['mean'][NORM])<1.e-10
    pin(OUT/'report.json',result)
    return result


if __name__=='__main__':
    run()

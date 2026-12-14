from pathlib import Path
from collections import Counter
import iter18_dev as d
import iter20_select as s
from bench_manifest import read,digest

def main():
    for folder in (d.OUT,d.DEV,d.POSE,d.GEO):
        assert digest(folder/'sealed.json')==read(folder/'report.json')['seal']
    old=read(d.OUT/'sealed.json')
    choices=old['choices']
    hashes={r['id']:r['sha'] for r in read(d.DEV/'sealed.json')}
    extra={r['id']:r['hash'] for r in read(d.POSE/'sealed.json')['rows']}
    kernel=read(d.OUT/'kernel/sealed.json')
    assert digest(d.OUT/'kernel/sealed.json')==old['kernel']
    ranks=read(d.GEO/'sealed.json')
    path=d.MASK.parent/'fill_candidates/sealed.json'
    assert digest(path)==read(d.MASK.parent/'fill_vote/protocol.json')['measurements']
    fill=read(path)
    high=read(d.MASK/'dev_gate.json')
    assert len(choices)==60 and set(choices)==hashes.keys()==extra.keys()==kernel.keys()==ranks.keys()==high.keys()
    counter=Counter()
    for i,r in choices.items():
        f=d.DEV/'blind'/(i+'.json')
        g=d.POSE/'blind'/(i+'.json')
        assert digest(f)==hashes[i] and digest(g)==extra[i]
        y=read(g)
        scores=read(f)['visual']
        keys=s.geo.KEYS
        scores={k:scores[k] for k in ('base','joint',*keys)}
        proposals={name:dict(t,source=t['source_sha']) for name,t in y['candidates'].items()}
        valid=[t for t in keys if scores[t]['ok']]
        assert all(fill[i][t]['ok'] and fill[i][t]['sha']==scores[t]['sha'] for t in valid)
        values={t:fill[i][t]['fill'] for t in valid}
        assert high[i]==(max(values.values())-min(values.values())>=s.geo.CUT)
        # Reuse only the two frozen ranking decisions, no model retraining or reference scoring.
        order=dict(hashes={t:scores[t]['sha'] for t in keys},valid=valid,fill=values,
                   kernel=[float(t==kernel[i]['after']) for t in keys],
                   matched=[float(t==ranks[i]['matched']) for t in keys])
        before,after,route=s.select(scores,proposals,order)
        assert before==r['base']==y['prior']
        if route=='pose':
            assert after==y['selected']
            after='rotated'
        assert after==r['combined']
        counter[route]+=1
    print(dict(n=sum(counter.values()),routes=dict(counter),dev_sha=digest(d.OUT/'sealed.json'),
          selection=digest(Path('iter20_select.py')),geometry=digest(Path('iter20_geometry.py'))))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    main()

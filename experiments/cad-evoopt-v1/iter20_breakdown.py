"""Report only. Verify the locked OCCT scores, then decompose by the recorded reason for switching."""
import os
from pathlib import Path
import numpy as np
from bench_manifest import read,digest
from iter20_score import ROOT,SELECT,OUT,ARMS,NORM,FIELDS,compare
from iter9_selective import summary
from iter2_joint import pin,sha

DEST=ROOT.parent/'confirm512_breakdown'


def run():
    state=read(ROOT/'finish/state.json')
    assert state['phase']=='completed' and digest(OUT/'report.json')==state['summary']
    r=read(OUT/'report.json')
    data=read(OUT/'paired.json')
    assert r['status']=='completed' and digest(OUT/'paired.json')==r['pairs']
    assert r['seal']==digest(SELECT/'sealed.json')=='ad25250f0d5f43a6a1aff6d0f79ec9949e1f1c761aecef9db52c7633453b26c9'
    assert r['metrics']==compare(data)['metrics']
    ids=sorted(data)
    roles={}
    for item in read(SELECT/'sealed.json')['rows']:
        i=item['id']
        path=SELECT/'blind'/(i+'.json')
        assert digest(path)==item['sha']
        rec=read(path)
        assert rec['method']==item['method'] and rec['id']==i
        assert all(sha(rec[a]['code'])==rec[a]['sha'] for a in ARMS)
        if rec['method']=='original':
            assert rec['original']==rec['combined'] and data[i]['original']==data[i]['combined']
        roles[i]=(rec['method'],'model' if rec['before'] in ('base','joint') else 'library')
    assert roles.keys()==data.keys() and len(roles)==512
    arrays={k:np.array([[data[i][a][k] for a in ARMS] for i in ids],float) for k in FIELDS}
    def group(keys):
        pick=np.array([roles[i] in keys for i in ids])
        base,test=arrays[NORM][pick].T
        return dict(summary(base,test),contribution=float((test-base).sum()/len(ids)),
            change={k:float((v[pick,1]-v[pick,0]).mean()) for k,v in arrays.items()})
    methods={key:group({x for x in roles.values() if x[0]==key}) for key in sorted({t[0] for t in roles.values()})}
    assert abs(sum(z['contribution'] for z in methods.values())-r['metrics'][NORM]['delta'])<1e-10
    pin(DEST/'report.json',dict(status='completed',n=512,source=state['summary'],script=digest(Path(__file__)),
        methods=methods,origin={a+'_'+b:group({(a,b)}) for a,b in sorted(set(roles.values()))}))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    assert read(ROOT/'finish/state.json')['phase']=='completed'
    DEST.mkdir(exist_ok=True)
    run()

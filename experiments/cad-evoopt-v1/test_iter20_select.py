"""Run isolated input-blind checks with the production rendering worker, without any evaluation answers."""
import iter20_select as s
import iter20_score as m
import iter20_finish as f
import numpy as np
from bench_manifest import digest


def checks():
    assert f.ROOT==m.ROOT==s.ROOT==s.geo.ROOT
    assert m.DATA_SHA==digest(s.abc.DATA/'report.json')
    assert tuple(len(a) for a in (s.abc.check()[0],))==(512,)
    def v(k,a,b=.9,ok=True):return dict(sha=k,value=a,reg=b,ok=ok)
    scores=dict(base=v('a',.74),joint=v('b',.75),neighbor0=v('c',.775),neighbor1=v('d',.78),neighbor2=v('e',.73))
    order=dict(hashes={k:t['sha'] for k,t in scores.items() if k.startswith('neighbor')})
    order.update(matched=[0,1,2],kernel=[0,1,2],fill={'neighbor0':.3,'neighbor1':.6,'neighbor2':.55},valid=order['hashes'])
    other=dict(extra0=dict(v('x',.795),turn=3,source='d'))
    assert s.select(scores,{},order)==('neighbor1','neighbor2','agreement')
    assert s.select(scores,other,order)==('neighbor1','extra0','pose')
    other['extra0'].update(reg=.88)
    assert s.select(scores,other,order)[1]=='neighbor2'
    other['extra0'].update(reg=.9,turn=0,source='a')
    assert s.select(scores,other,order)[1]=='neighbor2'
    assert s.select(dict(scores,base=v('a',.77)),{},order)==('base','base','original')
    assert s.select(dict(scores,joint=v('b',.78)),{},order)==('joint','joint','original')
    assert s.select(scores,{},dict(order,kernel=[0,2,1]))==('neighbor1','neighbor1','original')
    assert s.select(scores,{},dict(order,fill={k:.50 for k in order['hashes']}))[1]=='neighbor1'
    assert s.select({'base':dict(ok=False)},other,{})==('base','base','original')
    assert s.select(dict(scores,base=v('',0,ok=False)),{},order)[0]=='neighbor1'
    assert s.select(dict(scores,neighbor2=v('e',.93,ok=False)),{},order)[1]=='neighbor1'
    assert s.answer('bad',False)==dict(code='',sha=s.sha(''),valid_single=False)
    try:
        s.geo.choose(dict(order,valid={'neighbor1':'d'}),'neighbor1',{k:v for k,v in scores.items() if k.startswith('neighbor')})
    except AssertionError:pass
    else:raise AssertionError('missing geometry must not be silently dropped')


def orientation():
    # Synthetic asymmetric placement on the same OCCT sandbox used by the selector.
    raw='import cadquery as cq\nresult=cq.Workplane("XY").box(12,20,8,centered=(False,False,False))'
    bridge=s.cp.sandbox()
    orig=s.training_code
    try:
        s.training_code=lambda entry:raw
        k=1
        code=s.datum(bridge,dict(turn=k),dict(turn=k,source=s.sha(raw),sha=s.sha(s.transform(raw,k))))
    finally:
        s.training_code=orig
    dims,center,v=s.frame(bridge,code)
    assert np.allclose(dims,[20,12,8],atol=1.e-5)
    assert np.allclose(center,[10,6,4],atol=1.e-5) and np.isclose(v,1920)


if __name__=='__main__':
    checks()
    orientation()
    print('Selection and OCCT placement checks passed')

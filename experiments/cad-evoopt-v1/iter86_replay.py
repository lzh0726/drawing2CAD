"""Complete missing training-candidate fill measurements using only the same blind renders."""
from pathlib import Path
from bench_manifest import digest,read
from iter2_joint import sha,pin
from iter20_measurement_check import recover,replay


def complete(folder,img,key,code,old,order,bridge,threshold,render=replay):
    h=sha(code)
    assert old['ok'] and old['sha']==h==order['hashes'][key]
    if key in order['valid']:
        assert order['valid'][key]==h and order['fill'][key]>0
        return None
    assert key not in order['fill']
    initial=[]
    for name in ('measure','retry'):
        path=folder/name/'cache'/(h+'.json')
        row=read(path)
        assert row['ok'] is False and row['sha']==h and row['fill'] is None
        initial.append(digest(path))
    identity=sha(img['id']+'|'+key+'|'+h)
    jobs=folder/'supplement'/identity
    pin(jobs/'binding.json',dict(id=img['id'],program=h,key=key,baseline=old,inputs=initial,
        views=[digest(Path(p)) for p in img['images']],worker=digest(Path(bridge.__file__).with_name('cad_worker_a6000.py')),
        bridge=digest(Path(bridge.__file__)),rule=digest(Path(__file__))))
    assert len(img['images'])==8
    binding=digest(jobs/'binding.json')
    attempts=[]
    files=[]
    for j in range(5):
        path=jobs/f'attempt_{j}.json'
        if not path.exists():
            pin(path,dict(binding=binding,index=j,result=render(bridge,img,code,old)))
        event=read(path)
        assert event['binding']==binding and event['index']==j
        attempts.append(event['result'])
        files.append(digest(path))
    value=recover(attempts)
    pin(jobs/'outcome.json',dict(binding=binding,attempts=files,fill=value))
    if value is None:raise RuntimeError('No reproducible fill evidence')
    assert order['choice'] is None and order['matched'] is None and order['kernel'] is None
    order['valid'][key]=h
    order['fill'][key]=value
    values=list(order['fill'].values())
    order['high']=len(values)>1 and max(values)-min(values)>=threshold
    return identity,digest(jobs/'outcome.json')

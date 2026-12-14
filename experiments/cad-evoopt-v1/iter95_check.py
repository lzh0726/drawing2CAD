"""Recheck only the four training meshes with odd rays, using the original programs and evaluator."""
from pathlib import Path
import fcntl,os
import numpy as np
from bench_manifest import digest,read
from iter73_physical import pin,phys,NORM
import iter88_physical as replay
import iter93_odd as audit

OUT=audit.OUT.parent/'odd_occt'
SOURCE='392874ece65a4926153a5f4527348c0b550cba069f2e4dd0625a9fcfd22dc68c'


def edges(mesh):
    _,idx=np.unique(mesh.reshape(-1,3),axis=0,return_inverse=True)
    faces=idx.reshape(-1,3)
    pairs=np.column_stack([faces.ravel(),np.roll(faces,1,axis=1).ravel()])
    _,n=np.unique(np.sort(pairs,axis=1),axis=0,return_counts=True)
    return dict(open=int((n==1).sum()),nonmanifold=int((n>2).sum()),degenerate=int((pairs[:,0]==pairs[:,1]).sum()))


def run():
    assert digest(audit.OUT/'report.json')==SOURCE
    assert digest(audit.h.OUT/'report.json')==audit.SOURCE
    assert digest(audit.h.OUT/'sealed.json')==read(audit.h.OUT/'report.json')['seal']
    items,pool,anchors=audit.h.inputs()
    rows=read(audit.h.OUT/'sealed.json')['rows']
    tasks=[]
    for v in read(audit.OUT/'report.json')['audit']:
        i=v['index']
        q,*peers=pool[i]
        for data in v['details']:
            orig,edited=data['values']['96']
            if not edited['odd']:continue
            j=data['slot']
            assert orig['peer'] and edited['peer'] and not orig['target'] and not edited['target']
            assert v['selected']==anchors['geometry'][i] and data['selected']==(v['selected']==j)
            tasks.append(dict(index=i,q=q,peers=[peers[j]],edits=[rows[i]['edits'][j]],
                actions=[[0,False],[0,False],[0,True]],label='audit',approved=True,
                selected=data['selected'],approx=[orig['best'],edited['best']]))
    assert len(tasks)==len({t['index'] for t in tasks})==4
    pin(OUT/'protocol.json',dict(source=SOURCE,tasks=tasks,scripts={k:digest(Path(k+'.py')) for k in
        ('iter95_check','iter93_odd','iter89_held','iter88_physical','iter60_trial')},
        scope='Training audit only. Exact vertex equality for mesh incidence. No original scores or gates replaced.'))
    if not (OUT/'sealed.json').exists():replay.prepare(items,tasks)
    phys.state('compare')
    results,fp=phys.assess(items,tasks)
    blobs=dict(audit.meshes(items,sorted({j for t in tasks for j in [t['q'],t['peers'][0]]})))
    scans={j:edges(audit.geom(blob)[0][0]) for j,blob in blobs.items()}
    tests=[]
    for t,w in zip(tasks,results,strict=True):
        changed=w['status'][2]=='adjusted'
        assert w['original']==w['cut'] and (changed or w['final']==w['original'])
        tests.append(dict(index=t['index'],selected=t['selected'],approx=t['approx'],status=w['status'][2],
            target=scans[t['q']],peer=scans[t['peers'][0]],before=w['original'][NORM],after=w['final'][NORM] if changed else None,
            valid=[w[k]['valid_single'] for k in ('original','final')],timeout=w['original']['timeout'] or w['final']['timeout']))
    pin(OUT/'report.json',dict(n=4,status='completed',protocol=digest(OUT/'protocol.json'),seal=digest(OUT/'sealed.json'),
        scoring=fp,pairs=digest(OUT/'paired.json'),audit=tests))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    os.umask(0o077)
    os.nice(14)
    phys.OUT=replay.OUT=OUT
    for folder in ('blind','scores'):(OUT/folder).mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                phys.state('verify')
                run()
                phys.state('completed',4)
            except Exception:
                phys.state('attention_required')
                raise

"""Re-evaluate the original rotated shortlist on Dev-Mine without preselecting by silhouette."""
import os,time,fcntl
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from bench_manifest import read,publish,lines,digest,SIM
from iter2_joint import sha,pin
from iter18_mine import OUT as MINE,ORIG,EST,GEO,pose
from iter21_gap import REPORTS
from iter8_material import shape,meshes,OUT as LIB
from iter2_library import ix,training_code
from iter11_pose import verify,projections,inverse_view
from iter33_rank import scores,models
from iter52_score import assess

OUT=MINE.parent/'pose_pool_mine'
cv2.setNumThreads(1)


def state(phase,n=0):
    publish(OUT/'state.json',dict(phase=phase,n=n,at=time.time(),pid=os.getpid(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def inputs():
    verify()
    for folder,h in REPORTS.items():
        r=read(folder/'report.json')
        assert digest(folder/'report.json')==h and r['seal']==digest(folder/'sealed.json')
        assert r['protocol']==digest(folder/'protocol.json') and not r['timeouts']
    cfg=read(MINE/'protocol.json')
    assert cfg['sources']==[digest(f/'sealed.json') for f in (ORIG,GEO,EST/'mine')]
    assert all(digest(Path(f+'.py'))==v for f,v in cfg['scripts'].items())
    assert digest(ix.ROOT/'index.json')==cfg['gallery']
    assert digest(SIM/'split_audit.json')==cfg['split']
    audit=read(SIM/'split_audit.json')
    assert not any(audit['intersections'].values()) and digest(ix.PARENT)==audit['pool_candidates_sha256']
    path=SIM/'phase1_cases.jsonl'
    assert digest(path)==audit['phase1_cases_sha256']==cfg['queries']
    views={r['id']:dict(id=r['id'],images=r['images']) for r in lines(path) if r['split']=='dev_mine'}
    seal=read(MINE/'sealed.json')
    assert seal['admission']==digest(MINE/'admitted.json')
    extra=read(MINE/'admitted.json')['neighbors']
    fixed=read(ORIG/'admitted.json')['neighbors']
    first={v['id']:v['sha'] for v in read(ORIG/'sealed.json')}
    second={v['id']:v['sha'] for v in seal['rows']}
    assert len(views)==200 and views.keys()==fixed.keys()==extra.keys()==first.keys()==second.keys()
    group={}
    lock=digest(ORIG/'admitted.json')
    for i in sorted(views):
        a,b=[f/'blind'/(i+'.json') for f in (ORIG,MINE)]
        assert digest(a)==first[i] and digest(b)==second[i]
        x,y=read(a),read(b)
        assert x['lock']==lock and x['id']==y['answer']['id']==i and y['admission']==seal['admission']
        assert y['protocol']==seal['protocol'] and len(fixed[i])==len(x['candidates'])==3
        group[i]=(x,y,fixed[i],extra[i])
    return views,group


def prepare(views,group):
    names=['iter52_pool','iter52_score','iter33_rank','iter8_material','iter11_pose','iter11_datum',
           'iter13_val','iter21_gap','iter16_transfer','iter8_rank','iter2_bank','iter2_library']
    pin(OUT/'protocol.json',dict(scripts={k:digest(Path(k+'.py')) for k in names},
        earlier=digest(MINE/'report.json'),index=digest(ix.ROOT/'index.json'),
        arm='expanded',scope='200 Dev-Mine only. Rebuild native source frames and replay 593 fixed + 39 visual choices before scoring 210 previously unscored pose candidates.',
        rule='Only a previously unused rotation-pool candidate may override current. Maximize smaller of geometry and kernel gains over current. Require both >.02. No missing geometry for either.',
        gate='Mean Norm gain >=.010, lower95>0, nondecreasing Raw, Scale and single, zero timeouts. No automatic release.'))
    binding=digest(OUT/'protocol.json')
    if (OUT/'sealed.json').exists():return
    bridge=pose.cp.sandbox()
    def process(i):
        f=OUT/'blind'/(i+'.json')
        x,y,normal,extra=group[i]
        if not f.exists():
            known=set()
            rows={}
            def add(key,entry,code):
                rows[key]=dict(code=code,sha=sha(code),source=entry['id'],key=entry['key'],turn=entry.get('turn',0))
            for j,v in enumerate(normal):
                code=training_code(v)
                h=sha(code)
                assert x['candidates'][j]['sha']==h
                known.add(h)
                if x['candidates'][j]['ok']:add('f'+str(j),v,code)
            visuals={}
            for j,v in enumerate(extra):
                src=training_code(v)
                k=v['turn']
                if not k and sha(src) in known:continue
                key='extra'+str(j)
                raw=pose.transform(src,k) if k else src
                visuals[key]=pose.visual(bridge,views[i],raw)
                if not visuals[key]['ok']:continue
                if k or key==y['answer']['choice']:
                    dims,ctr,vol=pose.frame(bridge,src)
                    delta,_=pose.offset(k,dims,ctr)
                    if np.linalg.norm(delta)>=1.e-6*dims.max():
                        raw+='\nresult = result.translate('+repr(tuple(delta.tolist()))+')'
                    size,center,vnew=pose.frame(bridge,raw)
                    mat=pose.rotation(k)
                    assert np.allclose(size,abs(mat)@dims,rtol=1.e-5,atol=1.e-5)
                    assert np.allclose(center,mat@ctr+delta,atol=1.e-5*dims.max()) and np.isclose(vnew,vol,rtol=1.e-6)
                add(key,v,raw)
            old=y['answer']
            assert old['extra']==len(visuals) and old['usable']==sum(z['ok'] for z in visuals.values())
            assert pose.choose(x['candidates'][y['plans']['base']],visuals)==old['choice']
            prev=y['plans']['combined']
            current=old['choice'] if prev=='rotated' else 'f'+str(prev)
            if prev=='rotated':assert rows[current]['sha']==old['sha']
            pin(f,dict(id=i,protocol=binding,current=current,candidates=rows))
        row=read(f)
        assert row['id']==i and row['protocol']==binding and row['current'] in row['candidates']
        return i,row
    data={}
    with ThreadPoolExecutor(max_workers=6) as workers:
        for i,row in workers.map(process,group):
            data[i]=row
            if len(data)%5==0:state('replay',len(data))
    assert sum(len(v['candidates']) for v in data.values())==842
    state('rank')
    rank(views,data,binding)


def decide(c,current):
    raw={m:max(c,key=lambda k:c[k][m]) for m in ('kernel','geometry')}
    raw['consensus']=raw['kernel'] if raw['kernel']==raw['geometry'] else current
    options={k:min(c[k][m]-c[current][m] for m in ('kernel','geometry'))
             for k in c if k.startswith('extra') and k!=current and c[k]['measured'] and c[current]['measured']}
    raw['expanded']=max((k for k in options if options[k]>.02),key=options.get,default=current)
    return dict(current=current,**raw)


def rank(views,data,binding):
    needed={v['source']:v['key'] for row in data.values() for v in row['candidates'].values()}
    assert set(needed).isdisjoint(views)
    desc={}
    for part in read(ix.ROOT/'index.json'):
        p=ix.path(part['shard'])
        assert digest(p)==part['sha']
        with np.load(p,allow_pickle=False) as z:
            ids=z['ids'].tolist()
            wanted=[j for j,k in enumerate(ids) if k in needed]
            if not wanted:continue
            db,keys=z['desc'],z['keys']
            for j in wanted:
                assert needed[ids[j]]==keys[j]
                desc[ids[j]]=db[j].copy()
    assert desc.keys()==needed.keys()
    assert digest(LIB/'retrieved.json')==read(LIB/'report.json')['retrieved']
    geo=read(LIB/'retrieved.json')
    missing=sorted(needed.keys()-geo.keys())
    if missing:
        slots=[dict(id=i) for i in missing]
        for j,blob in meshes(slots,range(len(slots))):geo[missing[j]]=shape(blob)
    assert needed.keys()<=geo.keys()
    _,median=models()
    images,by_turn,programs,dims={},{},{},{}
    for i,row in data.items():
        pics=[cv2.imread(f,cv2.IMREAD_COLOR) for f in views[i]['images']]
        for name,v in row['candidates'].items():
            k=v['turn']
            key=(i,k)
            if key not in images:
                images[key]=ix.describe(inverse_view(pics,projections(k),k))[0]
                by_turn[key]=[]
            h=(i,name)
            by_turn[key].append(h)
            programs[h]=desc[v['source']]
            dims[h]=geo[v['source']] or median
    val=scores(images,by_turn,programs,dims)
    earlier=read(GEO/'sealed.json')
    before=read(EST/'mine/sealed.json')
    rows={}
    for i,row in data.items():
        c={name:dict(val[i,name],measured=geo[v['source']] is not None) for name,v in row['candidates'].items()}
        for method,expected in [('geometry',earlier[i]['matched']),('kernel',before[i]['after'])]:
            best=max((k for k in c if k.startswith('f')),key=lambda k:c[k][method])
            assert best=='f'+str(expected)
        rows[i]=dict(file=digest(OUT/'blind'/(i+'.json')),plans=decide(c,row['current']),ranks=c)
    pin(OUT/'sealed.json',dict(protocol=binding,rows=rows))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.nice(13)
    for name in ('blind','scores'):(OUT/name).mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('verify')
                prepare(*inputs())
                assess(OUT,state)
                state('completed',200)
            except Exception:
                state('attention_required')
                raise

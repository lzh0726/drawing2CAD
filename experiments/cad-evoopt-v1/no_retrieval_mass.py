"""Sealed Dev60 intervention. Use only per-object views, frozen weights and that object's programs."""
import base64
from concurrent.futures import ThreadPoolExecutor,as_completed
import fcntl
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from bench_manifest import MAN,RUN,digest,read,lines,publish
from iter2_joint import pin,sha
from iter2_retrieval import features  # pure view preprocessing; no index
from iter32_grid import fraction,STEP
from iter51_box import optimize
from no_retrieval_fork import cp,measure,OUT as SOURCE
from no_retrieval_datum import OUT as PRIOR

OUT=RUN/'no_retrieval/dev_mass_v1'


def sandbox():
    original=cp.patch_worker
    def patch(source):
        marker='            report = describe(shape)\n'
        text=original(source)
        assert text.count(marker)==1
        return text.replace(marker,marker+'''
            if request.get('lattice') and report['valid'] and solid_count==1:
                import numpy as np
                pts,faces=shape.tessellate(max(1e-6,max(report['dimensions'])*.0005),.12)
                if 0<len(faces)<120000:
                    v=np.asarray([p.toTuple() for p in pts],dtype='<f4')[np.asarray(faces,dtype=int)]
                    report['tri']=base64.b64encode(v.tobytes()).decode()
''')
    cp.patch_worker,cp.OUT=patch,OUT
    try:return cp.sandbox()
    finally:cp.patch_worker=original


def hints(rows):
    import torch
    from safetensors.torch import load_file
    from no_retrieval_material import MaterialNet,OUT as TRAIN,W
    receipt=read(TRAIN/'summary.json')
    assert receipt['passed'] and digest(W)==receipt['weights']
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    net=MaterialNet().eval()
    net.load_state_dict(load_file(str(W)),strict=True)
    v=torch.from_numpy(np.stack([features(r) for r in rows]))
    shuffled=v.reshape(-1,3,8,32,32)[:,:,[6,2,3,7,1,4,5,0]].reshape_as(v)
    with torch.inference_mode():
        def predict(x):return torch.cat([net(b).sigmoid() for b in x.split(8)]).numpy()
        return predict(v),predict(shuffled),digest(W)


def grid(bridge,item,px):
    try:
        ans=bridge.sandbox_run(dict(exec_render=True,render_views=False,lattice=True,
                                   code=item['code'],cand_timeout=90),timeout=145)
    except bridge.OCCTCandidateError:return
    if not ans.get('ok') or not ans['report'].get('tri'):return
    m=ans['report']
    v=np.frombuffer(base64.b64decode(m['tri']),'<f4').reshape(-1,3,3).astype(float)
    v=(v-np.array(item['center']))*px
    if abs(v).max()>STEP*16:return
    g,odd=fraction(v)
    exact=m['volume']*(px/STEP)**3
    if odd>80 or exact<=0 or abs(g.sum()/exact-1)>.12:return
    return np.clip(g,0.,1.)


def change(start,box,px,add):
    lo,hi=(np.array(box).reshape(2,3)-16)*STEP/px
    half=np.array(start['dimensions'])/2
    c=np.array(start['center'])
    if add:
        lo=np.maximum(-half,lo)
        hi=np.minimum(half,hi)
    else:
        lo=np.where(lo<=-half+STEP*.25/px,-half-STEP*.05/px,lo)
        hi=np.where(hi>=half-STEP*.25/px,half+STEP*.05/px,hi)
    if min(hi-lo)<=0:return
    a,b,csize=(hi-lo).tolist()
    op='fuse' if add else 'cut'
    return (start['code']+'\nimport cadquery as cq\n'
        'body = result.val() if isinstance(result, cq.Workplane) else result\n'
        f'probe = cq.Solid.makeBox({a!r},{b!r},{csize!r},{tuple((lo+c).tolist())!r})\n'
        f'result = body.{op}(probe)\n')


def overlap(g,v):
    return float(np.minimum(g,v).sum()/np.maximum(g,v).sum())


def trial(bridge,row,base,start,hint,control):
    pool=dict(C=base,anchored=start)
    px=float(cp.image_boxes(row['images'])[:,2:].max())/start['span']
    g=grid(bridge,start,px)
    def describe(a):return dict(material=overlap(a,hint),shuffle=overlap(a,control))
    events=[]
    arms=dict.fromkeys(('anchored','material','shuffled','visual','guarded'),'anchored')
    arms['C']='C'
    if g is None:return dict(pool=pool,arms=arms,events=events,grid=False)
    start.update(describe(g))
    cur='anchored'
    for n in range(3):
        options=[]
        for add in (False,True):
            box,before,after=optimize(g,hint,add)
            if box and after>=before+.012:options.append((after-before,box,add))
        if not options:break
        candidates=[]
        for inc,box,add in sorted(options,reverse=True):
            key=('add' if add else 'cut')+str(n)
            event=dict(key=key,parent=cur,grid_gain=inc,box=box)
            events.append(event)
            code=change(pool[cur],box,px,add)
            item=measure(bridge,row,code) if code else None
            if not item:continue
            if not np.allclose(item['dimensions'],start['dimensions'],rtol=1e-4):continue
            if not np.allclose(item['center'],start['center'],atol=1e-5*max(start['dimensions'])):continue
            a=grid(bridge,item,px)
            if a is None:continue
            item.update(describe(a))
            pool[key]=item
            if (item['material']>=pool[cur]['material']+.009 and item['reg']>=start['reg']-.012
                and item['score']>=start['score']-.012):
                candidates.append((item['material'],key,a))
        if not candidates:break
        _,cur,g=max(candidates,key=lambda p:p[0])
    options=[k for k,m in pool.items() if k!='C' and m['reg']>=start['reg']-.012 and m['score']>=start['score']-.012]
    for name,metric in [('material','material'),('shuffled','shuffle'),('visual','score'),('guarded','material')]:
        def permitted(m):
            visible=m['score']>start['score']+.001 and m['reg']>=start['reg']-.005
            if name=='guarded':return visible and m['material']>start['material']+.012
            if name=='visual':return visible
            return m[metric]>start[metric]+.012
        arms[name]=max((k for k in options if permitted(pool[k])),key=lambda k:pool[k][metric],default='anchored')
    return dict(pool=pool,arms=arms,events=events,grid=True)


def run():
    rows=lines(MAN/'image_dev.jsonl')
    assert len(rows)==60 and all(set(row)=={'id','images'} for row in rows)
    sources={}
    for parent in (PRIOR,SOURCE):
        seal=read(parent/'sealed.json')
        assert seal['protocol']==digest(parent/'protocol.json') and read(parent/'protocol.json')['retrieval'] is False
        assert len(seal['rows'])==60 and {r['id'] for r in rows}==set(seal['rows'])
        sources[parent]=seal['rows']
    bridge=sandbox()
    pred,control,weights=hints(rows)
    assert pred.shape==control.shape==(60,32,32,32) and np.isfinite(pred).all() and np.isfinite(control).all()
    pin(OUT/'protocol.json',dict(dataset='Dev-Evolve 60',retrieval=False,weights=weights,
        sources=[digest(f/'sealed.json') for f in (PRIOR,SOURCE)],images=digest(MAN/'image_dev.jsonl'),
        scripts={s:digest(Path(s)) for s in ('no_retrieval_mass.py','no_retrieval_material.py','iter32_grid.py',
            'iter51_box.py','iter2_retrieval.py','no_retrieval_fork.py','no_retrieval_audit.py')},
        primary='guarded vs anchored; Norm delta >=.01, no Raw loss, no loss of valid solids',
        controls='material, visual and shuffled-camera ranking only on the same proposed edits',
        rule='Fixed bounding planes. At most three steps, at most one cuboid per sign each step. Visible improvement required for primary.'))
    protocol=digest(OUT/'protocol.json')
    def source(d,i):
        f=d/'blind'/(i+'.json')
        assert digest(f)==sources[d][i]
        return read(f)
    def one(j):
        row=rows[j]
        i=row['id']
        dest=OUT/'blind'/(i+'.json')
        if not dest.exists():
            a,b=source(SOURCE,i),source(PRIOR,i)
            start={**a['pool'][a['arms']['guarded']],**b['pool'][b['arms']['guarded']]}
            assert sha(start['code'])==start['sha']
            obj=trial(bridge,row,a['pool']['C'],start,pred[j],control[j])
            pin(dest,dict(id=i,protocol=protocol,**obj))
        assert read(dest)['protocol']==protocol
        return i,digest(dest)
    marker={}
    with ThreadPoolExecutor(7) as ex:
        for f in as_completed([ex.submit(one,j) for j in range(len(rows))]):
            i,h=f.result()
            marker[i]=h
            publish(OUT/'progress.json',dict(phase='predict',n=len(marker)))
    pin(OUT/'sealed.json',dict(protocol=protocol,rows=marker))


def compare():
    from no_retrieval_audit import audit
    from iter2_joint import NORM,RAW,FIELDS
    audit(OUT)
    ids=sorted(read(OUT/'sealed.json')['rows'])
    pairs=read(OUT/'paired.json')
    rows=[read(OUT/'blind'/(i+'.json')) for i in ids]
    boot=np.random.default_rng(42).integers(60,size=(10000,60))
    def scores(name):
        return [pairs[i][row['arms'][name]] for i,row in zip(ids,rows)]
    ref=scores('anchored')
    arms={}
    for name in rows[0]['arms']:
        q=scores(name)
        delta=np.array([v[NORM]-r[NORM] for v,r in zip(q,ref)])
        arms[name]=dict(**{k:float(np.mean([v[k] for v in q])) for k in FIELDS},
            delta=float(delta.mean()),ci95=np.quantile(delta[boot].mean(1),[.025,.975]).tolist(),
            changed=sum(r['arms'][name]!='anchored' for r in rows),gain=int((delta>1e-6).sum()),
            hurt=int((delta< -1e-6).sum()),timeout=sum(v['timeout'] for v in q))
    a=arms['guarded']
    pin(OUT/'comparison.json',dict(n=60,arms=arms,grids=sum(r['grid'] for r in rows),
        trials=sum(len(r['events']) for r in rows),retained=sum(len(r['pool'])-2 for r in rows),
        passed=a['delta']>=.01 and a[RAW]>=arms['anchored'][RAW] and a['valid_single']==1 and not a['timeout'],
        seal=digest(OUT/'sealed.json'),paired=digest(OUT/'paired.json')))


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    OUT.mkdir(parents=True,exist_ok=True)
    if sys.argv[1:]==['score']:compare()
    else:
        with (OUT/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (OUT/'sealed.json').exists():run()
            subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'score'],check=True)

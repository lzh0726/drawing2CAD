"""Frozen image-only inference. One job contains one or more folders with PNGs 0..7."""
import base64
import fcntl
import hashlib
import os
import re
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from bench_manifest import RUN,read,digest,write,jsonl
import run_final500 as drv

NR=RUN/'no_retrieval'
INBOX=NR/'inbox'
DEST=NR/'inference'
FIXED=NR/'fresh128_v1/prospective/protocol.json'


def configure(name):
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,50}',name):
        raise ValueError('Invalid batch name')
    out=DEST/name
    if out.resolve()!=out:raise ValueError('Output path redirected')
    drv.F,drv.ENGINE,drv.SCRIPT=out,out/'service.json',Path(__file__).resolve()
    drv.service.RUN=out
    os.environ['EVO_IMAGE_JOB']=name
    return out


def prepare(name,out):
    from PIL import Image
    from io import BytesIO
    from iter2_joint import pin
    from center_probe import image_boxes
    root=INBOX/name
    assert root.resolve()==root and root.is_dir()
    subjects=sorted(root.iterdir())
    if not subjects:raise ValueError('No inputs')
    index={}
    for sub in subjects:
        if sub.is_symlink() or not sub.is_dir() or {p.name for p in sub.iterdir()}!={str(i)+'.png' for i in range(8)}:
            raise ValueError('Each object needs exactly 0.png to 7.png')
        planes=[]
        for j in range(8):
            p=sub/(str(j)+'.png')
            if p.resolve()!=p or not p.is_file():raise ValueError('Unexpected input link')
            with Image.open(p) as im:
                if im.format!='PNG' or im.size!=(256,256) or im.n_frames!=1:
                    raise ValueError('Expected eight ordered 256px square PNGs')
                rgba=im.convert('RGBA')
                img=Image.new('RGB',im.size,'white')
                img.paste(rgba,mask=rgba.getchannel('A'))
                planes.append(img.tobytes())
        key=hashlib.sha256(b''.join(planes)).hexdigest()[:24]
        if key in index:raise ValueError('Duplicate image set')
        paths=[]
        for j,data in enumerate(planes):
            p=out/'inputs'/key/f'{key}_{j}.png'
            buf=BytesIO()
            Image.frombytes('RGB',(256,256),data).save(buf,format='PNG')
            write(p,buf.getvalue(),immutable=True)
            paths.append(str(p))
        image_boxes(paths)
        index[key]=paths
    rows=[dict(id=k,images=index[k]) for k in sorted(index)]
    jsonl(out/'images.jsonl',rows)
    drv.check_source()
    recipe=read(FIXED)
    assert recipe['retrieval'] is False and all(digest(Path(s+'.py'))==h for s,h in recipe['files'].items())
    pin(out/'policy.json',dict(n=len(rows),recipe=digest(FIXED),script=digest(Path(__file__)),
        retrieval=False,lora=False,model=drv.MODEL,topology='A_mtp',selector='union',
        weights=recipe['weights'],judge=digest(drv.JUDGE),manifest=digest(out/'images.jsonl'),
        pixels={r['id']:[digest(Path(p)) for p in r['images']] for r in rows}))
    return rows


def sealed(out,s,rows):
    f=out/s/'sealed.json'
    if not f.exists():return None
    data=read(f)
    assert data['stage']==s and data['model']==drv.MODEL
    expected=dict(read(RUN/'bench/base/blind_protocol.json'),manifest=digest(out/'images.jsonl'))
    assert read(out/'blind_protocol.json')==expected
    win={r['id']:r for r in data['rows']}
    assert set(win)=={r['id'] for r in rows} and len(win)==len(data['rows'])
    for i,rec in win.items():
        p=out/s/i/'winning.json'
        assert rec['case_file']==str(p)
        winner=read(p)['winner']
        assert all(winner.get(k)==v for k,v in rec.items())
    return win


def infer(out,rows,seals):
    import no_retrieval_prospective as pipeline
    from iter2_joint import pin,sha
    from no_retrieval_fit64 import predict
    import no_retrieval_mass as mass
    from evo_search import Search
    pipeline.PRE=out
    mass.OUT=out
    worker=mass.sandbox()
    judge=read(drv.JUDGE)
    search=Search(SimpleNamespace(model=drv.MODEL,run=out),judge['weights'],judge['tau_sil'])
    search.render_cache=search.render_cache/'inference'/out.name
    lo,_,w0=mass.hints(rows)
    hi,w1=predict(rows)
    assert read(out/'policy.json')['weights']==[w0,w1]
    def one(j):
        row=rows[j]
        i=row['id']
        d=out/'outputs'/i
        if (d/'result.json').exists():
            rec=read(d/'result.json')
            assert rec['id']==i and rec['policy']==digest(out/'policy.json')
            if rec['valid_single']:assert digest(d/'result.step')==rec['step'] and digest(d/'result.py')==rec['code']
            return rec
        codes,choices,status=pipeline.solutions(search,worker,row,seals,lo[j],hi[j])
        code=codes['union']
        rec=dict(id=i,policy=digest(out/'policy.json'),valid_single=False,status=status,
                 selection=choices.get('union'),code=sha(code),original=sha(codes['C']))
        if code:
            try:
                raw,meta=worker.sandbox_run(dict(code=code),timeout=145)
                if meta['valid_single']:
                    check=worker.sandbox_run(dict(step_b64=base64.b64encode(raw).decode()),timeout=145)
                    if check['valid_single']:
                        write(d/'result.py',code.encode(),immutable=True)
                        write(d/'result.step',raw)
                        rec.update(valid_single=True,step=digest(d/'result.step'))
            except worker.OCCTCandidateError:
                rec.update(status='export_failed')
        pin(d/'result.json',rec)
        return rec
    with ThreadPoolExecutor(min(6,len(rows))) as ex:
        items=list(ex.map(one,range(len(rows))))
    pin(out/'report.json',dict(n=len(rows),valid_single=sum(r['valid_single'] for r in items),
        policy=digest(out/'policy.json'),choices={r['id']:digest(out/'outputs'/r['id']/'result.json') for r in items},
        seals={s:digest(out/s/'sealed.json') for s in seals},retrieval=False))


def main(name,out,check_only):
    drv.state('preflight')
    rows=prepare(name,out)
    if check_only:
        drv.state('checked','completed',n=len(rows))
        return
    if (out/'report.json').exists():
        assert read(out/'report.json')['policy']==digest(out/'policy.json')
        drv.state('already_completed','completed')
        return
    seals={}
    try:
        for s in ('A','B0','B','C'):
            if s=='C' and drv.owned():drv.execute(drv.SCRIPT,'stop',system=True)
            seals[s]=sealed(out,s,rows)
            if seals[s] is None:
                pid=drv.ready() if s!='C' else None
                drv.state(s,n=len(rows),service_pid=pid)
                drv.execute('evo_search.py','--stage',s,'--manifest',out/'images.jsonl','--run',out,
                            '--model',drv.MODEL,'--weights',drv.JUDGE)
                seals[s]=sealed(out,s,rows)
                assert seals[s] is not None
    finally:
        if drv.owned():drv.execute(drv.SCRIPT,'stop',system=True)
    assert not drv.owned() and prepare(name,out)==rows
    drv.state('reconstruct')
    infer(out,rows,seals)
    drv.state('complete','completed',n=len(rows),single=read(out/'report.json')['valid_single'])


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    if sys.argv[1:] in (['base'],['stop']):
        configure(os.environ['EVO_IMAGE_JOB'])
        drv.service.main()
    else:
        assert len(sys.argv)==2 or (len(sys.argv)==3 and sys.argv[2]=='--check')
        name=sys.argv[1]
        out=configure(name)
        out.mkdir(parents=True,exist_ok=True)
        with (out/'driver.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:main(name,out,len(sys.argv)==3)
            except Exception as exc:
                drv.state(read(out/'state.json')['stage'],'attention_required',error=type(exc).__name__)
                raise

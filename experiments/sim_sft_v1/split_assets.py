"""Read indexed official render rows and verify positive valid reference solids inside bwrap."""
import base64
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import io
import json
import os
import signal
import subprocess
import sys
import tempfile

from PIL import Image
import pyarrow.parquet as pq

ROOT = Path('/data/lzh')
SOURCE = ROOT/'datasets/zero_to_cad'
RUN = ROOT/'runs/sim_sft_v1'
OLD = ROOT/'vllm_rft'
sys.path.insert(0,str(OLD))
from cad_worker_bridge import MOUNTS, BASE, ENV, DEPS, RO, CPU_SLOTS

def sha_file(path):
    h=sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1<<20), b''): h.update(part)
    return h.hexdigest()

def publish(path, raw):
    path=Path(path)
    if path.exists():
        if path.read_bytes()!=raw: raise ValueError(f'Conflicting published file: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(raw); f.flush(); os.fsync(f.fileno())
    os.replace(f.name,path)

def jsonlines(rows):
    return ''.join(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n' for r in rows).encode()

def materialize(rows,dest_root,frozen_steps=None):
    """Return request-order records. Read official PNGs and STEP; no expert programs are loaded."""
    dest_root=Path(dest_root).resolve()
    if not (dest_root.is_relative_to(RUN) or dest_root.is_relative_to(ROOT/'cache')):
        raise ValueError('Unexpected asset destination')
    groups=defaultdict(dict)
    for r in rows:
        groups[r['shard']][r['row']]=r['id']
    if sum(map(len,groups.values()))!=len(rows): raise ValueError('Duplicate source row')
    passed={}
    columns=['uuid','num_renders','step_file']+['image_'+str(i) for i in range(8)]
    for shard,indices in sorted(groups.items()):
        src=(SOURCE/shard).resolve()
        if not src.is_relative_to(SOURCE/'data'): raise ValueError('Unexpected source shard')
        pf=pq.ParquetFile(src); begin=0
        for g in range(pf.num_row_groups):
            end=begin+pf.metadata.row_group(g).num_rows
            local={i-begin:s for i,s in indices.items() if begin<=i<end}; begin=end
            if not local: continue
            pos=0
            for batch in pf.iter_batches(batch_size=32,row_groups=[g],columns=columns,use_threads=False):
                for i in range(pos,pos+batch.num_rows):
                    if i not in local: continue
                    sid=local[i]; v=batch.slice(i-pos,1).to_pylist()[0]
                    if sid!=v['uuid'] or len(sid)!=36 or '/' in sid or v['num_renders']!=8: raise ValueError('Inconsistent source asset')
                    raw=v['step_file']; folder=dest_root/sid[:2]/sid
                    if not raw or not raw.lstrip().startswith(b'ISO-10303-21;'): raise ValueError('Malformed reference '+sid)
                    if frozen_steps is None:
                        step=folder/(sid+'.step'); publish(step,raw)
                    else:
                        step=Path(frozen_steps)/(sid+'.step')
                        if step.read_bytes()!=raw: raise ValueError('Frozen reference differs from official source: '+sid)
                    paths=[]
                    for j,k in enumerate(columns[3:]):
                        blob=v[k]
                        with Image.open(io.BytesIO(blob)) as image:
                            image.load()
                            if image.format!='PNG' or min(image.size)<=0: raise ValueError('Invalid view '+sid)
                        dest=folder/(sid+'_'+str(j)+'.png'); publish(dest,blob); paths.append(str(dest))
                    passed[sid]={'id':sid,'images':paths,'step_path':str(step),'step_sha256':sha256(raw).hexdigest()}
                pos+=batch.num_rows
    return [passed[r['id']] for r in rows]

def _probe(rows):
    base=MOUNTS/BASE; cad=MOUNTS/ENV
    cmd=['/usr/bin/nice','-n','8','/usr/bin/taskset','-c',str(next(CPU_SLOTS)),'/usr/bin/bwrap','--unshare-all','--die-with-parent','--new-session','--clearenv','--cap-drop','ALL','--ro-bind','/usr','/usr','--symlink','usr/bin','/bin','--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64','--ro-bind',DEPS/BASE,base,'--ro-bind',DEPS/ENV,cad,'--ro-bind',DEPS/ENV.parent/'system-libs','/cad-libs','--ro-bind',RO,'/runner','--ro-bind',OLD/'cad_worker_a6000.py','/runner/worker.py','--ro-bind',OLD/'rft_step_reference_probe.py','/diag.py','--proc','/proc','--dev','/dev','--tmpfs','/tmp','--tmpfs','/work','--chdir','/work','--setenv','HOME','/work','--setenv','TMPDIR','/tmp','--setenv','OMP_NUM_THREADS','1','--setenv','OPENBLAS_NUM_THREADS','1','--setenv','MALLOC_ARENA_MAX','2','--setenv','LD_LIBRARY_PATH',str(base/'lib')+':/cad-libs/usr/lib/x86_64-linux-gnu',cad/'bin/python','-IB','/diag.py']
    payload=[]; hashes={}
    for r in rows:
        data=Path(r['step_path']).read_bytes(); sid=r['id']; hashes[sid]=sha256(data).hexdigest()
        if r.get('step_sha256',hashes[sid])!=hashes[sid]: raise ValueError('Reference digest mismatch')
        payload.append({'id':sid,'detail':False,'step':base64.b64encode(data).decode()})
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True) as proc:
        try: out,err=proc.communicate(json.dumps(payload).encode(),timeout=180)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL);out,err=proc.communicate()
    passed={}
    for line in out.splitlines():
        try: item=json.loads(line)
        except ValueError: continue
        sid=item.get('id')
        if sid not in hashes or sid in passed: raise RuntimeError('Unexpected reference probe response')
        passed[sid]={'id':sid,'step_sha256':hashes[sid],'status':item['status'],'reference_usable':item.get('reference_usable',False)}
    missing=[r for r in rows if r['id'] not in passed]
    if missing and len(rows)>1:
        for r in missing: passed.update(_probe([r]))
    elif missing:
        raise RuntimeError('Isolated reference probe returned no evidence: '+missing[0]['id'])
    return passed

def probe_references(rows,workers=8):
    batches=[rows[i:i+16] for i in range(0,len(rows),16)]
    result={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(_probe,batches): result.update(part)
    if len(result)!=len(rows): raise ValueError('Reference probe cardinality changed')
    return result

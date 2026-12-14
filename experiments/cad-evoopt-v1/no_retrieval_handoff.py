"""One-shot handoff from an owned A_mtp process, never start or stop another service."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import time

D=Path('/data/lzh/cad_evoopt_v1')
ROOT=Path('/data/lzh/runs/cad_evoopt_v1/no_retrieval')
P=ROOT/'fresh128_v1/base'
OUT=ROOT/'material64_replay_v1'
PY='/data/lzh/envs/vllm-venv/bin/python'


def read(p):return json.loads(p.read_bytes())


def update(phase,**fields):
    tmp=OUT/'handoff.pending'
    tmp.write_text(json.dumps(dict(pid=os.getpid(),phase=phase,at=time.time(),**fields)))
    tmp.replace(OUT/'handoff.json')


def probe():
    state=read(P/'state.json')
    rec=read(P/'service.json')
    assert state['status']=='running' and state['stage'] in ('A','B0','B')
    assert rec['topology']=='A_mtp' and rec['pid']==state['service_pid']
    assert Path(rec['log']).resolve().parent==P
    for item,expected in [(state,b'no_retrieval_abc.py'),(rec,b'/data/models/Qwen4-35B-A3B')]:
        proc=Path('/proc')/str(item['pid'])
        assert proc.stat().st_uid==os.geteuid() and (proc/'cwd').resolve().is_relative_to(D.parent)
        assert expected in (proc/'cmdline').read_bytes().split(b'\0')
        assert (proc/'stat').read_text().rsplit(')',1)[1].split()[19]==item['start_ticks']
    return state,rec


def main():
    state,rec=probe()
    fd=os.pidfd_open(rec['pid'])
    assert rec==probe()[1]
    assert not (OUT/'sealed.json').exists()
    subprocess.run([PY,'-Bu','no_retrieval_replay.py','freeze'],stdin=subprocess.DEVNULL,check=True)
    update('await_release',owner=state['pid'],vllm=rec['pid'],protocol=hashlib.sha256((OUT/'protocol.json').read_bytes()).hexdigest())
    try:
        poll=select.poll()
        poll.register(fd,select.POLLIN)
        while not poll.poll(90000):
            if read(P/'state.json')['status']=='attention_required':raise RuntimeError('parent_error')
    finally:os.close(fd)
    for _ in range(36):
        s=read(P/'state.json')
        assert (s['pid'],s['start_ticks'])==(state['pid'],state['start_ticks']) and s['status']!='attention_required'
        if s['stage'] in ('C','sealed'):break
        assert s['stage']=='release_vllm'
        time.sleep(5)
    else:raise RuntimeError('incomplete_parent')
    for stage in ('A','B0','B'):
        assert len(read(P/stage/'sealed.json')['rows'])==128
    info=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.free,utilization.gpu,uuid','--format=csv,nounits,noheader']).decode().splitlines()
    used=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader']).decode().splitlines()
    gpus=[[c.strip() for c in line.split(',')] for line in info]
    assert len(gpus)==4 and all('A6000' in v[1] for v in gpus)
    idle=[i for i,name,mem,util,uid in gpus if int(mem)>46500 and int(util)<15 and uid not in used]
    if not idle:
        update('no_idle_gpu')
        return
    os.environ['CUDA_VISIBLE_DEVICES']=idle[0]
    update('run',gpu=int(idle[0]))
    subprocess.run([PY,'-Bu','no_retrieval_replay.py'],stdin=subprocess.DEVNULL,check=True)
    assert read(OUT/'summary.json')['n']==382
    update('complete',gpu=int(idle[0]))


if __name__=='__main__':
    assert __debug__ and Path.cwd()==D and not os.environ.get('CUDA_VISIBLE_DEVICES')
    os.umask(0o077)
    with (OUT/'handoff.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main()
        except Exception as exc:
            update('attention_required',error=type(exc).__name__)
            raise

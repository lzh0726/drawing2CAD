"""One-shot handoff. Never signal the inference engine, the label job or the sibling training."""
from pathlib import Path
import os,sys,time,subprocess,json,fcntl,select,hashlib
from no_retrieval_handoff import ROOT,D,P,PY,probe,read

OUT=ROOT/'material64_depth_v1'
DATA=ROOT/'first_depth_v1'
OTHER=ROOT/'material64_replay_v1'
MODES=('context','depth_loss','visibility')


def pin(name,obj):
    p=OUT/name
    text=json.dumps(obj,sort_keys=True)
    if p.exists():
        assert read(p)==obj
        return
    tmp=p.with_suffix('.partial')
    with tmp.open('x') as f:f.write(text)
    tmp.replace(p)


def update(phase,**kw):
    p=OUT/'handoff.pending'
    p.write_text(json.dumps(dict(pid=os.getpid(),phase=phase,at=time.time(),**kw)))
    p.replace(OUT/'handoff.json')


def fingerprint(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def hold(pid,name,start):
    fd=os.pidfd_open(pid)
    proc=Path('/proc')/str(pid)
    assert proc.stat().st_uid==os.geteuid() and (proc/'cwd').resolve().is_relative_to(D.parent)
    assert name.encode() in (proc/'cmdline').read_bytes().split(b'\0')
    assert (proc/'stat').read_text().rsplit(')',1)[1].split()[19]==str(start)
    return fd


def wait(fd):
    poll=select.poll()
    poll.register(fd,select.POLLIN)
    try:
        while not poll.poll(60000):
            assert read(P/'state.json')['status']!='attention_required'
    finally:os.close(fd)


def free():
    def smi(args):return subprocess.check_output(['nvidia-smi',args,'--format=csv,noheader,nounits']).decode().splitlines()
    active=smi('--query-compute-apps=gpu_uuid')
    rows=[[x.strip() for x in r.split(',')] for r in smi('--query-gpu=index,name,memory.free,utilization.gpu,uuid')]
    assert len(rows)==4 and all('A6000' in r[1] for r in rows)
    reserved=read(OTHER/'handoff.json').get('gpu')
    return [int(i) for i,_,mem,u,uid in rows if int(i)!=reserved and uid not in active and int(mem)>46500 and int(u)<15]


def call(mode,gpu):
    env=os.environ.copy()
    env['CUDA_VISIBLE_DEVICES']=str(gpu)
    env['OMP_NUM_THREADS']='2'
    env['OPENBLAS_NUM_THREADS']='1'
    with (OUT/(mode+'.log')).open('xb') as log:
        return subprocess.Popen([PY,'-B','-u','no_retrieval_depth_train.py',mode],stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,env=env)


def main():
    assert not (OUT/'sealed.json').exists()
    state,service=probe()
    fd=hold(service['pid'],'/data/models/Qwen4-35B-A3B',service['start_ticks'])
    assert state['pid']==read(OTHER/'handoff.json')['owner'] and read(OTHER/'handoff.json')['phase']=='await_release'
    data_fd=None
    if not (DATA/'summary.json').exists():
        try:data_fd=hold(int(sys.argv[1]),'no_retrieval_depth_data.py',sys.argv[2])
        except ProcessLookupError:assert (DATA/'summary.json').exists()
    update('freeze',service=service['pid'])
    assert call('freeze','').wait()==0
    policy=fingerprint(OUT/'protocol.json')
    update('await_release',service=service['pid'],policy=policy,data_pid=int(sys.argv[1]))
    wait(fd)
    if data_fd is not None:
        update('await_training_labels',data_pid=int(sys.argv[1]),policy=policy)
        wait(data_fd)
    meta=read(DATA/'summary.json')
    assert meta['passed'] and meta['n']==9223 and meta['protocol']==read(OUT/'protocol.json')['data_policy']
    for _ in range(90):
        s=read(P/'state.json')
        assert s['pid']==state['pid'] and s['start_ticks']==state['start_ticks'] and s['status']!='attention_required'
        a=read(OTHER/'handoff.json')
        if s['stage'] in ('C','sealed') and a['phase'] in ('run','complete','no_idle_gpu'):break
        time.sleep(4)
    else:raise RuntimeError('release_incomplete')
    assert all(len(read(P/k/'sealed.json')['rows'])==128 for k in ('A','B0','B'))
    assert fingerprint(OUT/'protocol.json')==policy
    available=free()
    if not available:
        update('no_idle_gpu')
        return
    # Reserve the earlier handoff's card even if the sibling is between processes.
    pending=[m for m in MODES if not (OUT/m/'fit.json').exists()]
    while pending:
        gpus=free()
        if not gpus:
            update('no_idle_gpu',pending=pending)
            return
        jobs={}
        for gpu,m in zip(gpus,pending):
            jobs[m]=(gpu,call(m,gpu))
        update('train',workers={k:[g,p.pid] for k,(g,p) in jobs.items()})
        statuses={k:p.wait() for k,(_,p) in jobs.items()}
        if any(statuses.values()):raise RuntimeError('failed_arms')
        pending=[k for k in pending if k not in jobs]
    weights={'initial':read(OUT/'protocol.json')['prior']}
    for m in MODES:
        r=read(OUT/m/'fit.json')
        assert r['protocol']==policy and r['mode']==m and r['updates']==3080
        assert r['dataset']==fingerprint(DATA/'summary.json') and r['weights']==fingerprint(OUT/m/'field.safetensors')
        weights[m]=r['weights']
    pin('sealed.json',dict(weights=weights,protocol=policy,dataset=fingerprint(DATA/'summary.json')))
    for _ in range(6):
        available=free()
        if available:break
        time.sleep(3)
    if not available:
        update('no_idle_gpu',phase_remaining='check')
        return
    p=call('check',available[0])
    update('check',gpu=available[0],child=p.pid)
    assert p.wait()==0 and read(OUT/'summary.json')['n']==382
    update('complete')


if __name__=='__main__':
    assert __debug__ and Path.cwd()==D and not os.environ.get('CUDA_VISIBLE_DEVICES')
    os.umask(0o077)
    with (OUT/'handoff.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main()
        except Exception as exc:
            update('attention_required',error=type(exc).__name__)
            raise

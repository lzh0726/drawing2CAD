"""Lifecycle of the service owned by this experiment only."""
import fcntl, hashlib, json, os, signal, socket, subprocess, sys, time, urllib.request
from pathlib import Path
sys.path.append('/data/lzh/vllm_rft')
import bench_vllm as bench
from rft_lora_service import check_process, smoke_request

RUN=Path('/data/lzh/runs/sim_sft_v1')
STATE=RUN/'service.json'
def read(path): return json.loads(path.read_bytes())
def write(path,data): bench.write(path,data)
def start(mode,adapters):
    receipt=read(bench.REPORT)
    assert receipt['winner']['topology']=='A_mtp'
    args=receipt['service_receipts'][0]['args'].copy()
    if adapters:
        args+=['--enable-lora','--max-loras',str(len(adapters)),'--max-lora-rank','16','--lora-modules']
        for name,path in adapters.items():
            cfg=read(path/'adapter_config.json')
            assert cfg['r']==16 and cfg['lora_alpha']==32
            args.append(f'{name}={path}')
    rec=read(STATE) if STATE.exists() else {}
    if rec and check_process(rec):
        if rec['args']!=args: raise RuntimeError('Live service config differs')
    else:
        if not bench.available(): raise RuntimeError('Four unloaded A6000s required')
        with socket.socket() as s: s.bind(('127.0.0.1',18080))
        log=RUN/f'vllm-{mode}-{time.time_ns()}.log'
        with log.open('x') as f:
            child=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,cwd=RUN)
        rec={'pid':child.pid,'start_ticks':Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19],
             'topology':'A_mtp','args':args,'log':str(log),'launched_at':time.time()}
        write(STATE,rec)
    end=time.monotonic()+1200
    while time.monotonic()<end:
        if not check_process(rec): raise RuntimeError('Service exited during startup')
        try: names={v['id'] for v in bench.get('http://127.0.0.1:18080/v1/models')['data']}
        except OSError: names=set()
        if {'qwen4-35b',*adapters}<=names: break
        time.sleep(3)
    else: raise RuntimeError('Service readiness timeout')
    if adapters:
        results={}
        for name,path in adapters.items():
            response=smoke_request(name,json.loads(bench.make_payload(-1)[0]))
            result={'status':'passed','adapter_sha256':hashlib.sha256((path/'adapter_model.safetensors').read_bytes()).hexdigest(),
                    'service_pid':rec['pid'],'request':response}
            results[name]=result
            if mode.startswith('smoke_'): write(path.parent/'smoke_vllm_load.json',result)
        write(RUN/f'{mode}_load.json',results)
    return rec

def stop():
    rec=read(STATE)
    if not check_process(rec):
        if bench.available(): return
        raise RuntimeError('Recorded service absent but GPUs occupied')
    fd=os.pidfd_open(rec['pid'])
    try:
        if not check_process(rec): raise RuntimeError('Service identity changed')
        signal.pidfd_send_signal(fd,signal.SIGTERM)
    finally: os.close(fd)
    for _ in range(240):
        if not check_process(rec) and bench.available(): return
        time.sleep(1)
    raise RuntimeError('Cards did not release')
if __name__=='__main__':
    mode=sys.argv[1]
    with (RUN/'service-launch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode=='stop': stop()
        elif mode=='base': start(mode,{})
        elif mode in ('smoke_rand','smoke_sim'):
            arm=mode.split('_')[-1]; start(mode,{'adapter_'+arm:RUN/'training'/arm/'smoke_adapter'})
        elif mode=='final': start(mode,{f'adapter_{a}':RUN/f'adapter_{a}' for a in ('sim','rand')})
        else: raise SystemExit('Unexpected mode')

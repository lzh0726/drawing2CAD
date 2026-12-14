"""Start the paired LoRA inference service for the smoke test or the final validation."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

import bench_vllm as bench

RUN=bench.ROOT/'runs/rft_iter1'
SERV=bench.SERV
EP='http://127.0.0.1:18080'
ALIAS='rft_iter1'
STATE=SERV/'rft_iter1_lora_service.json'


def check_process(rec):
    proc=Path('/proc')/str(rec['pid'])
    try:
        ticks=proc.joinpath('stat').read_text().rsplit(')',1)[1].split()[19]
        cmd=proc.joinpath('cmdline').read_bytes().rstrip(b'\0').split(b'\0')
        expected=list(map(os.fsencode,rec['args']))
        return (proc.stat().st_uid==os.getuid() and ticks==str(rec['start_ticks'])
                and os.getsid(rec['pid'])==rec['pid'] and cmd[-len(expected):]==expected)
    except (FileNotFoundError,ProcessLookupError):
        return False


def stop(rec):
    if not check_process(rec):
        raise RuntimeError('Recorded LoRA process identity mismatch')
    fd=os.pidfd_open(rec['pid'])
    try:
        if not check_process(rec): raise RuntimeError('LoRA process changed')
        signal.pidfd_send_signal(fd,signal.SIGTERM)
    finally:
        os.close(fd)
    for _ in range(180):
        if not check_process(rec) and bench.available(): return
        time.sleep(1)
    raise RuntimeError('Waiting for release of four cards')


def smoke_request(model, template):
    body={**template,'model':model,'logprobs':True,'top_logprobs':1}
    req=urllib.request.Request(EP+'/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=900) as resp:
        result=json.load(resp)
    c=result['choices'][0]
    tokens=result['usage']['completion_tokens']
    msg=c['message']
    text=msg.get('content') or ''
    reasoning=msg.get('reasoning_content') or msg.get('reasoning') or ''
    if result.get('model')!=model or c['finish_reason'] not in ('stop','length') or tokens<=0 or not (text or reasoning):
        raise RuntimeError('LoRA smoke completion was not usable')
    trace=c.get('logprobs') or {}
    return {'served_model':result['model'],'finish_reason':c['finish_reason'],'completion_tokens':tokens,
            'content_sha256':hashlib.sha256(text.encode()).hexdigest(),'reasoning_chars':len(reasoning),
            'token_logprob_sha256':hashlib.sha256(json.dumps(trace,sort_keys=True).encode()).hexdigest() if trace else None}


def run(stage):
    ad=RUN/('smoke_adapter' if stage=='smoke' else 'final_adapter')
    cfg=json.loads((ad/'adapter_config.json').read_bytes())
    if cfg['r']!=32 or cfg['lora_alpha']!=64 or cfg.get('peft_type')!='LORA':
        raise ValueError('Expected r32 LoRA export')
    digest=hashlib.sha256((ad/'adapter_model.safetensors').read_bytes()).hexdigest()
    historical=json.loads(bench.REPORT.read_bytes())
    if historical['winner']['topology']!='A_mtp': raise RuntimeError('Locked benchmark changed')
    original,=historical['service_receipts']
    args=original['args']+['--enable-lora','--max-lora-rank','32','--lora-modules',f'{ALIAS}={ad}']
    log=SERV/f'rft_iter1_{stage}_lora_{time.time_ns()}.log'
    rec=json.loads(STATE.read_bytes()) if STATE.is_file() else {}
    live=bool(rec and check_process(rec))
    if live and (rec['args']!=args or rec['adapter_sha256']!=digest):
        raise RuntimeError('Different LoRA service already active')
    if not live:
        if not bench.available(): raise RuntimeError('Four cards required after training exits')
        with socket.socket() as test: test.bind(('127.0.0.1',18080))
        with log.open('x') as f:
            proc=subprocess.Popen(args,cwd=SERV,env=bench.child_env('0,1,2,3'),stdout=f,stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL,start_new_session=True)
        rec={'pid':proc.pid,'start_ticks':Path(f'/proc/{proc.pid}/stat').read_text().rsplit(')',1)[1].split()[19],
             'args':args,'stage':stage,'adapter_sha256':digest,'log':str(log)}
        bench.write(STATE,rec)
    until=time.monotonic()+3600
    while time.monotonic()<until:
        if not check_process(rec):
            raise RuntimeError('LoRA engine exited. See '+rec['log'])
        try:
            models={v['id']:v for v in bench.get(EP+'/v1/models')['data']}
        except OSError:
            time.sleep(3)
            continue
        if {bench.ALIAS,ALIAS} <= models.keys(): break
        time.sleep(3)
    else:
        raise RuntimeError('LoRA endpoint startup exceeded 1 hour')
    payload=json.loads(bench.make_payload(-1)[0])
    receipts={alias:smoke_request(alias,payload) for alias in (bench.ALIAS,ALIAS)}
    if not check_process(rec): raise RuntimeError('LoRA process changed during smoke')
    bench.write(RUN/('smoke_vllm_load.json' if stage=='smoke' else 'final_vllm_load.json'),
                {'status':'passed','adapter_sha256':digest,'service_pid':rec['pid'],'requests':receipts,'stage':stage})
    print(stage,'LoRA registered and served',rec['pid'],flush=True)

if __name__=='__main__':
    os.umask(0o077)
    with (SERV/'rft_iter1_service.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sys.argv[1:] in (['smoke'],['final']):
            run(sys.argv[1])
        elif sys.argv[1:]==['stop-smoke']:
            rec=json.loads(STATE.read_bytes())
            if rec['stage']!='smoke': raise ValueError('Expected smoke service')
            stop(rec)
        else:
            raise SystemExit('Use smoke | stop-smoke | final')

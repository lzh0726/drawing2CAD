"""A6000-only synthetic vLLM throughput and ordered-image checks."""
import base64
import collections
import concurrent.futures
import contextlib
import csv
import fcntl
import hashlib
import io
import json
import os
import pathlib
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

P = pathlib.Path
ROOT = P('/data/lzh')
ENV = ROOT / 'envs/vllm-venv'
MODEL = P('/data/models/Qwen4-35B-A3B')
SERV = ROOT / 'runs/services'
BENCH = ROOT / 'runs/preflight'
REPORT = BENCH / 'bench_report.json'
ALIAS = 'qwen4-35b'
DIGITS = '72941853'
WEIGHT_BYTES = {'non_mtp': 111929274360, 'mtp': 1717249536}
TIMEOUT = 900

def write(path, obj):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    tmp.replace(path)

def nvidia(fields):
    text = subprocess.check_output(['nvidia-smi', '--query-gpu='+fields,
            '--format=csv,noheader,nounits'], text=True, timeout=8)
    return [list(map(int,row)) for row in csv.reader(text.splitlines())]

def available():
    active = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid',
             '--format=csv,noheader,nounits'],text=True,timeout=8).strip()
    return not active and len(nvidia('index')) == 4

def meminfo():
    m={s.split(':')[0]: int(s.split()[1])*1024 for s in P('/proc/meminfo').read_text().splitlines() if ':' in s}
    return {'total':m['MemTotal'], 'available':m['MemAvailable'], 'in_use':m['MemTotal']-m['MemAvailable']}

def get(url):
    with urllib.request.urlopen(url,timeout=6) as r: return json.load(r)

def make_payload(index):
    from PIL import Image, ImageDraw, ImageFont
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',154)
    seq=DIGITS if index<0 else DIGITS[index%8:]+DIGITS[:index%8]
    image_parts=[]
    digests=[]
    for i,num in enumerate(seq):
        im=Image.new('RGB',(256,256),'white')
        draw=ImageDraw.Draw(im)
        draw.rectangle((8,8,247,247),outline='#506070',width=3)
        draw.text((128,128),num,anchor='mm',font=font,fill='black')
        if index>=0:
            # Unique synthetic cards exercise vision preprocessing for each sample.
            draw.point((index+16,i+16),fill='gray')
        buf=io.BytesIO()
        im.save(buf,format='PNG')
        raw=buf.getvalue()
        digests.append(hashlib.sha256(raw).hexdigest())
        image_parts.append({'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(raw).decode()}})
    parts=image_parts+[{'type':'text','text':'Read the large central digit on each of the eight cards in input order. Reply with only the eight digits concatenated.'}]
    req={'model':ALIAS,'messages':[{'role':'user','content':parts}], 'temperature':0,
         'max_tokens':1024,'chat_template_kwargs':{'reasoning_effort':'low'}}
    return json.dumps(req).encode(), seq, digests

def request(endpoint, case):
    data,expected,hashes=case
    req=urllib.request.Request(endpoint+'/v1/chat/completions',data=data,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=TIMEOUT) as response: answer=json.load(response)
    choice=answer['choices'][0]
    msg=choice['message']
    content=msg['content']
    reasoning=msg.get('reasoning_content') or msg.get('reasoning') or ''
    supplied=sum(p.get('type')=='image_url' for p in json.loads(data)['messages'][0]['content'])
    usage=answer['usage']
    return {'expected':expected,'answer':content,'image_count':supplied,'response_image_count':answer.get('image_count'),
            'image_sha256':hashes,'reasoning_chars':len(reasoning),'reasoning_key':'reasoning_content' if msg.get('reasoning_content') else 'reasoning' if msg.get('reasoning') else None,
            'finished':choice['finish_reason'],'prompt_tokens':int(usage['prompt_tokens']),
            'completion_tokens':int(usage['completion_tokens']),
            'passed':(supplied==8 and answer.get('image_count',8)==8 and content==expected and
                      choice['finish_reason']=='stop' and bool(reasoning.strip()) and
                      '<think>' not in reasoning and '</think>' not in content and
                      int(usage['prompt_tokens'])>0 and int(usage['completion_tokens'])>0)}

def monitor(rows, stop, failures):
    try:
        while not stop.is_set():
            rows.append(nvidia('index,utilization.gpu,memory.used'))
            stop.wait(1)
    except Exception as e:
        failures.append(type(e).__name__)

def measure(endpoints, concurrency, inputs):
    # Prepare input images before measuring HTTP service throughput.
    failures=[]; rows=[]; rec=[]; stop=threading.Event()
    thread=threading.Thread(target=monitor,args=(rows,stop,failures))
    thread.start()
    t=time.monotonic()
    try:
        with concurrent.futures.ThreadPoolExecutor(concurrency) as pool:
            futures=[pool.submit(request,endpoints[i%len(endpoints)],case) for i,case in enumerate(inputs)]
            for future in concurrent.futures.as_completed(futures):
                try: rec.append(future.result())
                except Exception as e: failures.append(type(e).__name__)
    finally:
        sec=time.monotonic()-t
        stop.set()
        thread.join()
    by_gpu={}
    for idx in range(4):
        observed=[v for snap in rows for v in snap if v[0]==idx]
        if observed:
            by_gpu[idx]={'mean_util_pct':statistics.mean(v[1] for v in observed),'mean_memory_mib':statistics.mean(v[2] for v in observed),'peak_memory_mib':max(v[2] for v in observed)}
    completed=sum(r['completion_tokens'] for r in rec)
    prompt=sum(r['prompt_tokens'] for r in rec)
    return {'concurrency':concurrency,'n_sent':len(inputs),'n_received':len(rec),'exact_with_separate_reasoning':sum(r['passed'] for r in rec),
            'seconds':sec,'generation_tok_s':completed/sec,'prompt_plus_generation_tok_s':(prompt+completed)/sec,
            'prompt_tokens':prompt,'completion_tokens':completed,'finish_reasons':dict(collections.Counter(r['finished'] for r in rec)),
            'gpu_samples':len(rows),'gpus':by_gpu,'gpu_utilization_mean':statistics.mean(v['mean_util_pct'] for v in by_gpu.values()) if len(by_gpu)==4 else None,
            'errors':dict(collections.Counter(failures)),'passed':not failures and len(by_gpu)==4 and len(rec)==len(inputs) and all(r['finished']=='stop' for r in rec)}

def child_env(gpus):
    dirs={'HOME':'home','XDG_CACHE_HOME':'cache','XDG_CONFIG_HOME':'config','XDG_DATA_HOME':'share','XDG_STATE_HOME':'state','XDG_RUNTIME_DIR':'runtime',
          'HF_HOME':'cache/hf','PIP_CACHE_DIR':'cache/pip','VLLM_CACHE_ROOT':'cache/vllm','TRITON_CACHE_DIR':'cache/triton',
          'TORCH_EXTENSIONS_DIR':'cache/torch','TMPDIR':'tmp','CUDA_CACHE_PATH':'cache/cuda','NUMBA_CACHE_DIR':'cache/numba',
          'TORCHINDUCTOR_CACHE_DIR':'cache/inductor','VLLM_CONFIG_ROOT':'config/vllm','MPLCONFIGDIR':'cache/matplotlib','TIKTOKEN_CACHE_DIR':'cache/tiktoken'}
    env={k:str(ROOT/v) for k,v in dirs.items()}
    for folder in env.values(): P(folder).mkdir(parents=True,exist_ok=True,mode=0o700)
    return {**os.environ,**env,'HF_ENDPOINT':'https://hf-mirror.com','HF_HUB_OFFLINE':'1',
            'CUDA_VISIBLE_DEVICES':gpus,'PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1',
            'PATH':str(ENV/'bin')+':'+os.environ['PATH']}

def start(mode, owned, attempt):
    if not available(): raise RuntimeError('GPU(s) already occupied by a compute process')
    if mode=='B':
        jobs=[('0,1',18081,2),('2,3',18083,2)]
    else:
        jobs=[('0,1,2,3',18080,4)]
    endpoints=[]
    for gpu_ids,port,size in jobs:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            probe.bind(('127.0.0.1',port))
        args=[str(ENV/'bin/vllm'),'serve',str(MODEL),'--served-model-name',ALIAS,
              '--host','127.0.0.1','--port',str(port),'--tensor-parallel-size',str(size),
              '--load-format','safetensors','--dtype','bfloat16','--kv-cache-dtype','auto','--max-model-len','32768',
              '--gpu-memory-utilization','0.90','--max-num-seqs','24','--enable-prefix-caching',
              '--reasoning-parser','qwen4','--limit-mm-per-prompt','{"image":16}','--trust-remote-code']
        if size==4: args.append('--enable-expert-parallel')
        if mode=='A_mtp': args+=['--speculative-config','{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}']
        p_log=SERV/f'{attempt}-{mode}-{port}.log'
        with p_log.open('x') as log:
            env=child_env(gpu_ids)
            if mode=='B':
                node=0 if gpu_ids.startswith('0') else 1
                cpulist=P(f'/sys/devices/system/node/node{node}/cpulist').read_text().strip()
                args=['/usr/bin/taskset','-c',cpulist,*args]
                env['PYTORCH_ALLOC_CONF']='pinned_max_round_threshold_mb:1024'
            p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env,cwd=SERV,start_new_session=True)
        owned.append(p)
        write(SERV/f'vllm-{port}.pid.json',{'pid':p.pid,'start_ticks':P(f'/proc/{p.pid}/stat').read_text().split()[21],'args':args,'log':str(p_log),'mode':mode})
        endpoints.append(f'http://127.0.0.1:{port}')
    deadline=time.monotonic()+3600
    while time.monotonic()<deadline:
        if any(p.poll() is not None for p in owned): raise RuntimeError('vLLM exited during startup; see service log')
        try:
            if all(any(m['id']==ALIAS for m in get(u+'/v1/models')['data']) for u in endpoints): return endpoints
        except (OSError,ValueError): pass
        time.sleep(4)
    raise RuntimeError('vLLM startup timeout')

def release(owned):
    for p in owned:
        try: os.killpg(p.pid,signal.SIGTERM)
        except ProcessLookupError: pass
    for p in owned:
        try: p.wait(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL)
            p.wait()
    owned.clear()
    for _ in range(40):
        if available(): break
        time.sleep(1)

def do():
    os.umask(0o077)
    SERV.mkdir(parents=True,exist_ok=True)
    BENCH.mkdir(parents=True,exist_ok=True)
    lock=(SERV/'vllm-bench.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if REPORT.exists() and json.loads(REPORT.read_text()).get('status')=='passed': raise RuntimeError('preflight already passed')
    trials={}; scores=[]; owned=[]
    m=meminfo()
    report={'status':'running','trials':trials,'host_ram_bytes':m,'weight_bytes':WEIGHT_BYTES,
            'model':str(MODEL),'run_id':time.time_ns(),'heldout_access':False,'benchmark':'48 distinct synthetic requests per trial; completion tokens divided by wall seconds'}
    report.update(gpu_metrics='nvidia-smi device utilization and total memory.used at 1 s, from first submission through final response',
                  lock_rule='highest aggregate completion tok/s without transport failures or truncated completions; use average GPU utilization as tie breaker',
                  smoke8_image_count_definition='counted ordered image parts in actual HTTP request; response image_count checked when supplied',
                  model_config_sha256=hashlib.sha256((MODEL/'config.json').read_bytes()).hexdigest(),
                  vllm_version=subprocess.check_output([str(ENV/'bin/python'),'-IB','-c','from importlib.metadata import version; print(version("vllm"))'],text=True).strip())
    write(REPORT,report)
    try:
        free_pair_bytes=min(sum(r[1] for r in nvidia('index,memory.total')[start:start+2])*1048576*.90 for start in (0,2))
        modes=['A','A_mtp']
        if WEIGHT_BYTES['non_mtp']<=free_pair_bytes and m['in_use']<95*1024**3:
            modes.append('B')
        else:
            trials['B']={'status':'skipped','reason':'per-replica native BF16 weights exceed paired GPU budget or host RAM limit','gpu_pair_budget_bytes':int(free_pair_bytes)}
        smoke=make_payload(-1)
        # Each measured batch sees equal numbers of fresh image inputs; disjoint hash sets avoid warm-cache advantages.
        batches={c:[make_payload(i+(0 if c==16 else 48)) for i in range(48)] for c in (16,24)}
        for mode in modes:
            try:
                endpoints=start(mode,owned,time.time_ns())
                trial=trials[mode]={'status':'smoke8','endpoints':endpoints,'smoke8':[request(ep,smoke) for ep in endpoints]}
                if not all(s['passed'] for s in trial['smoke8']): raise RuntimeError('ordered smoke8 failed')
                trial['load']=[]
                for c,inputs in batches.items():
                    trial['load'].append(measure(endpoints,c,inputs))
                    write(REPORT,report)
                trial['status']='measured'
                for r in trial['load']:
                    if r['passed']: scores.append({k:r[k] for k in ['generation_tok_s','gpu_utilization_mean','concurrency']} | {'topology':mode,'endpoints':endpoints})
                if mode=='A' and not scores: raise RuntimeError('both baseline batch sizes failed')
            except Exception as e:
                trials.setdefault(mode,{})['error']=str(e)
                if mode=='A': raise
            finally:
                write(REPORT,report)
                release(owned)
        winner=max(scores,key=lambda r:(r['generation_tok_s'],r['gpu_utilization_mean']))
        endpoints=start(winner['topology'],owned,time.time_ns())
        smoke_final=[request(ep,smoke) for ep in endpoints]
        if not all(s['passed'] for s in smoke_final): raise RuntimeError('restarted winner failed smoke8')
        report.update(status='passed',winner=winner,final_smoke=smoke_final,service_pids=[p.pid for p in owned])
        write(REPORT,report)
        owned.clear()
    except BaseException as e:
        report.update(status='failed',error=str(e))
        write(REPORT,report)
        if owned: release(owned)
        raise

if __name__=='__main__':
    def interrupt(*_):
        raise SystemExit('controller interrupted')
    signal.signal(signal.SIGTERM,interrupt)
    do()


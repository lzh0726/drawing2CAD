"""Locked, resumable vLLM evaluation. Importing this module does not open held-out data."""
import concurrent.futures as cf
from contextlib import contextmanager
import base64
import fcntl
import hashlib
import importlib.util
import json
import os
import queue
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError
import urllib.request
from urllib.parse import urlsplit

BASE = Path('/data/lzh')
ROOT = BASE / 'rsi'
CODE = BASE / 'vllm_rft'
PRE = BASE / 'runs/preflight'
OUT = BASE / 'runs/p0_vllm_test500'
OPS = BASE/'runs/p0_vllm_test500_ops'
OLD_RUNNER_HASH='551e47d305c58a2cacb2cd09961d3e7a82ef85bcb87cdcf1009a7fdd714cf611'
MODEL = 'qwen4-35b'
WEIGHTS = '/data/models/Qwen4-35B-A3B'

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

p = module('locked_helpers', BASE / 'p0/legacy-scripts/p0_holdout.py')

class ServiceError(RuntimeError):
    pass

class CircuitOpen(RuntimeError):
    pass

class Requests:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = 0
        self.open = threading.Event()

    @contextmanager
    def tracking(self):
        if self.open.is_set():
            raise CircuitOpen('Three consecutive infrastructure failures')
        with self.lock:
            self.active += 1
        try:
            yield
        finally:
            with self.lock:
                self.active -= 1

    def active_requests(self):
        with self.lock:
            return self.active

def context(runtime, requests):
    class VllmContext(p.context_type(runtime)):
        def chat(self, messages, max_tokens=None, temperature=0.0, reasoning_effort=None,
                 timeout=600, retries=3):
            if temperature != 0.0 or reasoning_effort not in (None,'low'):
                raise ValueError('Harness changed inference settings')
            body = {'model':MODEL, 'messages':messages, 'temperature':0.0,
                    'max_tokens':max_tokens or self.default_max_tokens,
                    'chat_template_kwargs':{'reasoning_effort':'low'}}
            req = urllib.request.Request(self.endpoint,json.dumps(body).encode(),
                                         {'Content-Type':'application/json'})
            for attempt in range(retries):
                try:
                    with requests.tracking(), urllib.request.urlopen(req,timeout=max(1800,timeout)) as resp:
                        val = json.load(resp)
                    choice = val['choices'][0]
                    usage = val['usage']
                    pt,ct = usage['prompt_tokens'],usage['completion_tokens']
                    msg = choice['message']
                    finish = choice['finish_reason']
                    if finish not in ('stop','length') or type(pt)!=int or type(ct)!=int or pt<1 or ct<0:
                        raise ValueError('Invalid inference completion')
                    self.prompt_tokens += pt
                    self.generated_tokens += ct
                    self.llm_calls += 1
                    self.truncated_any |= finish=='length'
                    return {'content':msg.get('content') or '',
                            'reasoning':msg.get('reasoning_content') or msg.get('reasoning') or '',
                            'finish_reason':finish,'usage':usage}
                except (OSError,ValueError,KeyError,IndexError,TypeError) as e:
                    if attempt+1==retries or (isinstance(e,HTTPError) and 400<=e.code<500 and e.code!=429):
                        raise ServiceError(f'{type(e).__name__}: {e}') from e
                    time.sleep(2**attempt)
    return VllmContext

def metric(runtime, bridge, raw, truth):
    invalid = {'valid_any':False,'valid_single':False,**dict.fromkeys(p.IOU,0.)}
    try:
        code = runtime.extract_code(raw)
    except (SyntaxError, ValueError):
        return invalid
    attempts = []
    for limit in (60, 180, 600):
        try:
            rec = bridge.sandbox_run({'code':code,'truth_b64':truth}, timeout=limit)
            values = {k:float(rec['metrics'][k]) for k in p.IOU}
            if not all(0 <= v <= 1.000001 for v in values.values()):
                raise RuntimeError('Invalid geometry metric')
            return {'valid_any':rec['valid'],'valid_single':rec['valid_single'],**values}
        except bridge.OCCTCandidateError:
            return invalid
        except bridge.OCCTScoringTimeout as exc:
            attempts.append({'phase':exc.phase,'reason':exc.reason,'cpu_limit':exc.cpu_limit,
                             'wall_limit':limit,'observed_geometry':exc.geometry})
    return {**invalid,'status':'scoring_timeout','code_sha256':p.sha(code.encode()),'attempts':attempts}


def timeout_audit(rows_by_gen):
    records = []
    for gen, rows in rows_by_gen.items():
        for sid,row in rows.items():
            expired = {k:row[k] for k in ('b1','final') if row[k].get('status')=='scoring_timeout'}
            if expired:
                records.append({'generation':gen,'id':sid,'stages':expired,'status':'scoring_timeout'})
    dest = OUT/'timeout_cases.jsonl'
    tmp = dest.with_suffix('.jsonl.tmp')
    with tmp.open('w',encoding='utf8') as f:
        for row in sorted(records,key=lambda r:(r['generation'],r['id'])):
            f.write(json.dumps(row,allow_nan=False)+'\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(dest)


def cache(path,pin,make):
    if path.exists():
        row=p.read(path)
        if row['id']!=path.stem or row['pin']!=pin or row['digest']!=p.digest_json(row['payload']):
            raise RuntimeError(f'Cache mismatch at {path}')
        return row['payload']
    value=make()
    p.save(path,{'id':path.stem,'pin':pin,'payload':value,'digest':p.digest_json(value)})
    return value

def evaluate_cases(items, generate, score, n, requests, bridge, gen, errors, ledger, fully_cached, on_timeout):
    """Model and CAD pools overlap. Account for failures once per completed case."""
    rows, failures = {}, {}
    failed_types = (ServiceError, bridge.OCCTInfrastructureError)
    for turn in range(2):
        todo = iter(items if turn==0 else [it for it in items if it['id'] in failures])
        ready = queue.SimpleQueue()
        futures = {}
        with cf.ThreadPoolExecutor(max_workers=n) as gpu, cf.ThreadPoolExecutor(max_workers=20) as cad:
            def attach(pool, fn, it, stage):
                fut=pool.submit(fn,it)
                futures[fut]=it,stage
                fut.add_done_callback(ready.put)
            def submit():
                it=next(todo,None)
                if it is not None: attach(gpu,generate,it,'generate')
            for _ in range(n): submit()
            while futures:
                fut=ready.get()
                it,stage=futures.pop(fut)
                sid=it['id']
                try:
                    result=fut.result()
                except failed_types as exc:
                    failures[sid]={'stage':stage,'error':str(exc),'time':time.time()}
                    errors.append({'generation':gen,'id':sid,**failures[sid]})
                    p.save(OUT/'service_errors.json',errors)
                    case=(gen,sid)
                    if case not in ledger: ledger.append(case)
                    if len(ledger)>=3:
                        requests.open.set()
                        for future in futures: future.cancel()
                        raise CircuitOpen(f'Three consecutive infrastructure failures: {ledger}') from exc
                else:
                    if stage=='generate':
                        attach(cad,score,it,'score')
                    else:
                        rows[sid]=result
                        if sid not in fully_cached: ledger.clear()
                        failures.pop(sid,None)
                        if any(result[k].get('status')=='scoring_timeout' for k in ('b1','final')):
                            on_timeout(sid,result)
                if stage=='generate': submit()
        if not failures: break
    return rows,failures


def measure(requests,stop,path,errors):
    try:
        with path.open('a',encoding='utf8') as f:
            while not stop.wait(1):
                if not requests.active_requests(): continue
                raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu',
                       '--format=csv,noheader,nounits'],text=True,timeout=5)
                util={int(line.split(',')[0]):int(line.split(',')[1]) for line in raw.splitlines()}
                if set(util)!=set(range(4)): raise RuntimeError('Four devices required')
                if requests.active_requests():
                    f.write(json.dumps([util[i] for i in range(4)])+'\n')
                    f.flush()
    except Exception as exc:
        errors.append(repr(exc))

def endpoints_for(win):
    result=[]
    for endpoint in win['endpoints']:
        u=urlsplit(endpoint)
        if u.scheme!='http' or u.hostname!='127.0.0.1' or not u.port or u.query or u.fragment or u.username:
            raise ValueError('Expected local vLLM endpoint')
        result.append(f'http://127.0.0.1:{u.port}/v1/chat/completions')
    if not result: raise ValueError('No benchmarked endpoint')
    return result

def run():
    bench=p.read(PRE/'bench_report.json')
    eq=p.read(PRE/'occt_equiv_report.json')
    if bench.get('status')!='passed' or eq.get('status')!='passed':
        raise RuntimeError('Preflight gates are not green')
    env=p.read(PRE/'vllm_env.json')
    if (env.get('status')!='passed' or not env.get('registered') or len(env.get('devices',[]))!=4
            or eq.get('n_cases')!=20 or eq.get('readonly_verified')!=129
            or eq.get('infrastructure_failures')!=0 or not eq.get('finite_paired_cases')
            or any(not 0 <= eq['max_abs_diff'][k] < 1e-6 for k in p.IOU)
            or not bench.get('final_smoke') or not all(x.get('passed') for x in bench['final_smoke'])):
        raise RuntimeError('Incomplete stage-0 receipts')
    revision=OPS/'revision2'
    gates=p.read(revision/'dev20_equivalence.json')
    if not (gates.get('status')=='passed' and gates.get('n_cases')==20
            and gates.get('infrastructure_failures')==0 and gates.get('readonly_verified')==129
            and all(0<=gates['max_abs_diff'][k]<1e-6 for k in p.IOU)):
        raise RuntimeError('Revised worker did not pass the 20-case equivalence gate')
    for name,key in [('cad_worker_bridge.py','bridge_sha256'),('cad_worker_a6000.py','worker_sha256')]:
        if p.sha((CODE/name).read_bytes())!=gates[key] or p.sha((revision/(name+'.before')).read_bytes())!=eq[key]:
            raise RuntimeError(f'OCCT implementation changed after gate: {name}')
    win=bench['winner']
    endpoints=endpoints_for(win)
    threads=int(win['concurrency'])
    if threads not in (16,24): raise ValueError('Unexpected concurrency')
    import cad_worker_bridge as bridge
    sys.path[:0]=[str(ROOT),str(ROOT/'readonly_eval')]
    import gate_evaluator as gate
    import runtime_runner as runtime
    def integrity():
        v=gate.verify_readonly_integrity()
        if v['checked_files']!=129 or not(v['integrity_ok'] and v['all_readonly']):
            raise RuntimeError('Frozen scoring integrity check failed')
    integrity()
    cad_slots=threading.BoundedSemaphore(20)
    sandbox=bridge.sandbox_run
    def limited_sandbox(*args,**kwargs):
        with cad_slots:
            return sandbox(*args,**kwargs)
    active_case=threading.local()
    def exec_sandbox(payload, **kwargs):
        if not payload.get('exec_render') or not getattr(active_case,'scope',None):
            return limited_sandbox(payload,**kwargs)
        gen,sid=active_case.scope
        # Keep the ID, full harness callsite and phase available across a native crash.
        call=active_case.call=active_case.call+1
        digest=p.digest_json(payload)
        frame=sys._getframe(1)
        site=[]
        while frame is not None:
            if Path(frame.f_code.co_filename).name=='cad_harness.py':
                site.append([frame.f_code.co_name,frame.f_lineno])
            frame=frame.f_back
        event={'generation':gen,'id':sid,'operation':'exec_render','call':call,
               'harness_stack':site,'request_sha256':digest}
        path=OPS/'revision2'/'render_calls'/gen/sid/f'{call:03d}-{digest}.json'
        p.save(path,{**event,'state':'started'})
        try:
            result=limited_sandbox(payload,**kwargs)
        except bridge.OCCTInfrastructureError as exc:
            p.save(path,{**event,'state':'infrastructure_error','error':str(exc)})
            raise
        p.save(path,{**event,'state':'returned','ok':result['ok'],'phase':result.get('phase'),
                     'failure_kind':result.get('failure_kind'),'error':str(result.get('error',''))[:300]})
        return result

    runtime.sandbox_run=exec_sandbox
    bridge.sandbox_run=limited_sandbox
    def identities():
        for ep in endpoints:
            port=urlsplit(ep).port
            saved=p.read(BASE/'runs/services'/f'vllm-{port}.pid.json')
            pid=saved['pid']
            proc=Path('/proc')/str(pid)
            args=(proc/'cmdline').read_bytes().split(b'\0')
            if (proc.stat().st_uid!=os.getuid() or os.fsencode(WEIGHTS) not in args
                    or proc.joinpath('stat').read_text().rsplit(')',1)[1].split()[19]!=str(saved['start_ticks'])
                    or not any(saved['args']==entry['args'] for entry in bench['service_receipts'])
                    or not any(args[i:i+len(saved['args'])]==list(map(os.fsencode,saved['args'])) for i in range(2))):
                raise RuntimeError('Winning server PID or weight path changed')
        identities=[p.service_identity(e,MODEL) for e in endpoints]
        if any(v.get('root') not in (MODEL,WEIGHTS) for v in identities):
            raise RuntimeError('vLLM source weight path changed')
        return identities
    identity=identities()
    p.probe(runtime)
    hold=BASE/'holdout'
    cases,assets,overlap=p.inputs(hold/'test.jsonl',hold/'steps',None)
    requests=Requests()
    Ctx=context(runtime,requests)
    files=p.pinned_files(ROOT)
    pins={'weights':WEIGHTS,'model':MODEL,'models':identity,'endpoints':endpoints,'files':files,
          'cases':assets,'test_ids':p.TEST_IDS,'system':p.SYSTEM,'temperature':0,'reasoning_effort':'low',
          'max_tokens':12288,'concurrency':threads,'cad_workers':20,
          'code':{str(f.name):p.sha(f.read_bytes()) for f in [Path(__file__),Path(p.__file__),
              CODE/'cad_worker_bridge.py',CODE/'cad_worker_a6000.py']},
          'bench':p.digest_json(bench),'occt_equiv':p.digest_json(eq),'environment':p.digest_json(env)}
    manifest=OUT/'protocol.json'
    if not manifest.exists() and any(x.name not in ('.lock','last_failure.json') for x in OUT.iterdir()):
        raise RuntimeError('Pre-existing outputs without a pinned protocol')
    if manifest.exists():
        original=p.read(manifest)
        if pins!=original:
            import copy
            compatible=copy.deepcopy(pins)
            compatible['code'][Path(__file__).name]=OLD_RUNNER_HASH
            for name,key in [('cad_worker_bridge.py','bridge_sha256'),('cad_worker_a6000.py','worker_sha256')]:
                compatible['code'][name]=eq[key]
            if compatible!=original or p.sha((OPS/'runner_before_recovery.py').read_bytes())!=OLD_RUNNER_HASH:
                raise RuntimeError('Protocol drift')
            p.save(revision/'operation_protocol.json',{'original_pin':p.digest_json(original),'implementation':pins['code'],
                   'chat_cache_sha256':p.sha((CODE/'p0_chat_resume.py').read_bytes()),'metric_wall_seconds_per_stage':[60,180,600],'worker_gate_sha256':p.digest_json(gates),'score_timeout_policy':'zero flagged stage after all three score attempts','candidate_timeout_policy':'return ordinary candidate failure to the frozen harness','geometry_algorithm':'frozen',
                   'server_processes':[p.read(BASE/'runs/services'/f'vllm-{urlsplit(ep).port}.pid.json') for ep in endpoints]})
            pins=original
    else:
        p.save(manifest,pins)
    overall=p.digest_json(pins)
    ordered=[i['id'] for i in cases]
    order={sid:i for i,sid in enumerate(ordered)}
    history=OUT/'service_errors.json'
    errors=p.read(history) if history.exists() else []
    report={'protocol_sha256':overall,'generations':{},'paired_final':{}}
    final_by_gen={}
    unresolved={}
    ledger=[]
    completed={}
    timeout_log=OUT/'timeout_cases.jsonl'
    if not timeout_log.exists(): timeout_audit(completed)
    for gen in p.GENERATIONS:
        if identities()!=identity: raise RuntimeError('Endpoint identity changed')
        folder=ROOT/'archive'/gen
        harness=runtime.load_harness_module(folder)
        gp=p.digest_json([overall,gen])
        pred_dir=OUT/gen/'predictions'
        score_dir=OUT/gen/'scores'
        def generate(it):
            sid=it['id']
            endpoint=endpoints[order[sid]%len(endpoints)]
            def infer():
                ctx=Ctx(folder,endpoint,MODEL,'low',12288)
                from p0_chat_resume import bind_chat_cache
                bind_chat_cache(ctx,OPS/'chat_cache'/gen/sid,gp,sid,p)
                active_case.scope=(gen,sid)
                active_case.call=0
                try:
                    return p.infer(it,harness,ctx,runtime)
                finally:
                    active_case.scope=None
            return cache(pred_dir/(sid+'.json'),gp,infer)
        def score(it):
            sid=it['id']
            pred=generate(it)
            def calc():
                truth=base64.b64encode((hold/'steps'/(sid+'.step')).read_bytes()).decode()
                before=metric(runtime,bridge,pred['b1'],truth)
                final=before if pred['b1']==pred['final'] else metric(runtime,bridge,pred['final'],truth)
                return {**{k:pred[k] for k in ('prompt_tokens','completion_tokens','llm_calls')},
                        'b1':before,'final':final}
            return cache(score_dir/(sid+'.json'),p.digest_json([gp,p.digest_json(pred)]),calc)
        previous={it['id'] for it in cases if (score_dir/(it['id']+'.json')).is_file() and (pred_dir/(it['id']+'.json')).is_file()}
        completed[gen]={}
        def keep_timeout(sid,result):
            completed[gen][sid]=result
            timeout_audit(completed)
        pilot=OUT/'pilot_gate.json'
        if gen==p.GENERATIONS[0]:
            if not pilot.exists():
                pilot_cases=cases[:10]
                stop=threading.Event()
                monitor_errors=[]
                path=OUT/'pilot_util.jsonl'
                monitor=threading.Thread(target=measure,args=(requests,stop,path,monitor_errors))
                monitor.start()
                try:
                    pilot_rows,pilot_errors=evaluate_cases(pilot_cases,generate,score,threads,requests,bridge,gen,errors,ledger,previous,keep_timeout)
                    if pilot_errors: raise RuntimeError('Pilot has unresolved infrastructure failures')
                finally:
                    stop.set()
                    monitor.join()
                sample=[pilot_rows[it['id']] for it in pilot_cases]
                counters=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
                means=[statistics.mean(col) for col in zip(*counters)] if counters else []
                util=statistics.mean(means) if means else 0
                valid=sum(row['final']['valid_single'] for row in sample)
                passed=valid>=9 and len(means)==4 and min(means)>0 and util>=70 and not monitor_errors
                p.save(pilot,{'passed':passed,'generation':gen,'ids':ordered[:10],'pin':overall,
                              'valid_single':valid,'n':10,'infra_aborts':0,'gpu_mean':util,
                              'gpu_means':means,'timed_samples':len(counters),'monitor_errors':monitor_errors})
            decision=p.read(pilot)
            if not decision['passed'] or decision['pin']!=overall: raise RuntimeError('Pilot gate not passed')
        by_id,missing=evaluate_cases(cases,generate,score,threads,requests,bridge,gen,errors,ledger,previous,keep_timeout)
        completed[gen]=by_id
        timeout_audit(completed)
        if missing:
            unresolved[gen]=missing
            p.save(revision/'unresolved_current.json',unresolved)
            continue
        rows=[by_id[sid] for sid in ordered]

        final_by_gen[gen]=[r['final'] for r in rows]
        def summarize(ix):
            ix=list(ix)
            agg=p.aggregate(rows,ix)
            f=agg['final']
            costs=[{'prompt_tokens':rows[i]['prompt_tokens'],'generated_tokens':rows[i]['completion_tokens']} for i in ix]
            agg['gate_score']=gate.compute_gate_score({
                 'iou_paper_normalized':{'all_mean':f['iou_paper_normalized']},
                 'iou_scale_aligned':{'all_mean':f['iou_scale_aligned']},'iou_raw':{'all_mean':f['iou_raw']},
                 'valid_any_rate':f['valid_any'],'valid_single_rate':f['valid_single']},costs)['gate_score']
            return agg
        report['generations'][gen]={'all':summarize(range(len(cases))),
                             'overlap200':summarize(i for i,sid in enumerate(ordered) if sid in overlap)}
        p.save(OUT/gen/'summary.json',report['generations'][gen])
    p.save(revision/'unresolved_current.json',unresolved)
    if unresolved:
        raise RuntimeError('Unresolved geometry metrics; predictions retained; see operations report')
    for a,b in [('gen_000','gen_004'),('gen_004','gen_014'),('gen_000','gen_014')]:
        first,last=final_by_gen[a],final_by_gen[b]
        report['paired_final'][f'{b}_minus_{a}']={**p.paired(first,last),'mean_delta':{
            k:statistics.mean(float(y[k])-float(x[k]) for x,y in zip(first,last,strict=True))
            for k in ('valid_any','valid_single',*p.IOU)}}
    integrity()
    if identities()!=identity or p.pinned_files(ROOT)!=files or p.inputs(hold/'test.jsonl',hold/'steps',None)[1]!=assets:
        raise RuntimeError('Inputs or endpoint changed')
    p.save(OUT/'summary.json',report)

if __name__=='__main__':
    os.umask(0o077)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            run()
        except BaseException as exc:
            p.save(OUT/'last_failure.json',{'error':repr(exc),'time':time.time()})
            raise

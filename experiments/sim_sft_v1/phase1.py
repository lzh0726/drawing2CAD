"""Paired, restartable Dev-Evolve/Dev-Mine evaluation with candidate/GT isolation."""
import base64
import concurrent.futures as cf
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
import urllib.request
from urllib.error import HTTPError

BASE=Path('/data/lzh')
LEGACY=BASE/'vllm_rft'
RSI=BASE/'rsi'
RUN=BASE/'runs/sim_sft_v1'
API='http://127.0.0.1:18080/v1/chat/completions'
GENS=('gen_000','gen_014')
MODEL='qwen4-35b'
sys.path[:0]=[str(LEGACY),str(RSI),str(RSI/'readonly_eval')]
import p0_vllm_holdout as transport
import runtime_runner as runtime
import cad_worker_bridge as bridge
import gate_evaluator
p=transport.p
class Admission(transport.Requests):
    def __init__(self):
        super().__init__()
        self.slots=threading.BoundedSemaphore(24)

    @contextmanager
    def tracking(self):
        with self.slots, super().tracking():
            yield

requests=Admission()
cad_slots=threading.BoundedSemaphore(20)
sandbox=bridge.sandbox_run


def limited(*args,**kw):
    with cad_slots:
        return sandbox(*args,**kw)


bridge.sandbox_run=runtime.sandbox_run=limited
class Ctx(p.context_type(runtime)):
    def chat(self,messages,max_tokens=None,temperature=0.0,reasoning_effort=None,timeout=600,retries=3):
        if temperature!=0.0 or reasoning_effort not in (None,'low'):
            raise ValueError('Unexpected harness generation settings')
        payload={'model':self.model,'messages':messages,'temperature':0.0,
                 'max_tokens':max_tokens or self.default_max_tokens,'chat_template_kwargs':{'reasoning_effort':'low'}}
        req=urllib.request.Request(self.endpoint,json.dumps(payload).encode(),{'Content-Type':'application/json'})
        for i in range(retries):
            try:
                with requests.tracking(), urllib.request.urlopen(req,timeout=max(timeout,1800)) as response:
                    data=json.load(response)
                break
            except OSError as exc:
                if i+1==retries or (isinstance(exc,HTTPError) and 400<=exc.code<500 and exc.code!=429):
                    raise transport.ServiceError(str(exc)) from exc
                time.sleep(2**i)
        choice,=data['choices']
        u=data['usage']
        msg=choice['message']
        finish=choice['finish_reason']
        if data.get('model')!=self.model or finish not in ('length','stop') or type(u['prompt_tokens'])!=int or type(u['completion_tokens'])!=int or u['prompt_tokens']<1 or u['completion_tokens']<0:
            raise ValueError('Unexpected model route, token counts or finish reason')
        self.prompt_tokens+=u['prompt_tokens']
        self.generated_tokens+=u['completion_tokens']
        self.llm_calls+=1
        self.truncated_any|=finish=='length'
        return {'content':msg.get('content') or '', 'finish_reason':finish,'usage':u}



def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump_lines(path,records):
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf8',dir=path.parent,delete=False) as f:
        for r in records:
            f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,path)


def attached_messages(messages,directory):
    clean=[]
    for message in messages:
        content=message['content']
        if isinstance(content,list):
            parts=[]
            for part in content:
                if part['type']=='image_url':
                    url=part['image_url']['url']
                    if not url.startswith('data:image/'): raise ValueError('Unexpected image origin')
                    header,b64=url.split(',',1)
                    bits=base64.b64decode(b64,validate=True)
                    key=digest(bits)
                    dest=directory/'blobs'/key
                    if not dest.exists():
                        dest.parent.mkdir(exist_ok=True,parents=True)
                        with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as f:
                            f.write(bits)
                        os.replace(f.name,dest)
                    parts.append({'type':'image','sha256':key,'mime':header.split(';')[0][5:]})
                else:
                    parts.append(part)
            content=parts
        clean.append({'role':message['role'],'content':content})
    return clean


def inference(row,gen,model=MODEL,trace_dir=None):
    if gen not in GENS: raise ValueError('Unpinned generation')
    folder=RSI/'archive'/gen
    harness=runtime.load_harness_module(folder)
    events=[]
    calls=[]
    class Capture(Ctx):
        def chat(self,messages,*args,**kwargs):
            resp=super().chat(messages,*args,**kwargs)
            txt=resp['content']
            if '<think>' in txt or '</think>' in txt: raise ValueError('Reasoning mixed into visible content')
            calls.append((txt,self.prompt_tokens,self.generated_tokens,self.truncated_any))
            if trace_dir is not None:
                events.append({'kind':'chat','messages':attached_messages(messages,trace_dir),
                    'answer':txt,'usage':resp['usage'],'finish_reason':resp['finish_reason']})
            return resp

        def exec_cad(self,raw_text,*args,**kwargs):
            rec=super().exec_cad(raw_text,*args,**kwargs)
            if trace_dir is not None:
                events.append({'kind':'exec','exec_code':rec.get('exec_code'),'ok':rec['ok'],
                    'error':rec.get('error'),'failure_kind':rec.get('failure_kind'),'report':rec.get('report')})
            return rec

    ctx=Capture(folder,API,model,'low',12288)
    original_fix=harness._exec_fix_loop
    boundary=[]
    def capture_fix(*args,**kw):
        out=original_fix(*args,**kw)
        if not boundary: boundary.append((ctx.prompt_tokens,ctx.generated_tokens,ctx.truncated_any))
        return out
    harness._exec_fix_loop=capture_fix
    out=harness.solve_case({'id':row['id'],'images':row['images'],'messages':[{'role':'system','content':p.SYSTEM}]},ctx)
    if out['id']!=row['id'] or not calls or not boundary: raise ValueError('Incomplete gen harness')
    def code_text(text):
        pre=ctx.get_helper_preamble()
        if pre:
            try: code=runtime.extract_code(text)
            except (ValueError,SyntaxError): return text
            if '# helpers' not in code: return pre+'\n\n'+code
        return text
    def stage(text,count):
        return {'text':code_text(text),'prompt_tokens':count[0],'generated_tokens':count[1],'truncated':bool(count[2])}
    stages={'b0':stage(calls[0][0],calls[0][1:]),'b1':stage(out['b1_text'],boundary[0]),
            'final':stage(out['text'],(ctx.prompt_tokens,ctx.generated_tokens,ctx.truncated_any))}
    rec={'id':row['id'],'gen':gen,'model':model,'stages':stages,
         'harness_trace':out['trace'],'llm_calls':ctx.llm_calls,'sandbox_calls':ctx.sandbox_calls}
    if trace_dir is not None: rec['events']=events
    return rec


def score_prediction(row,rec,score_stages):
    truth=base64.b64encode(Path(row['step_path']).read_bytes()).decode()
    scores={}
    rec['reference_status']='usable'
    try:
        for stage in score_stages:
            s=rec['stages'][stage]
            if s['text'] not in scores:
                scores[s['text']]=transport.metric(runtime,bridge,s['text'],truth)
            s['score']=scores[s['text']]
    except bridge.OCCTInfrastructureError as exc:
        if not re.search(r'CAD_exit_1 truth_import ValueError: no_valid_solid(?:$|\s)',str(exc)): raise
        rec['reference_status']='unscorable_truth'
        for stage in score_stages: rec['stages'][stage]['score']=None
    return rec


def run_case(row,gen,model=MODEL,*,trace_dir=None,score_stages=('b0','b1','final')):
    return score_prediction(row,inference(row,gen,model,trace_dir),score_stages)


def sim_tag(old,new,kind):
    before=old['stages']['final'] if kind=='A1' else new['stages']['b1']
    after=new['stages']['final']
    steps=old['harness_trace']['vis_trace']+new['harness_trace']['vis_trace']
    crit=' '.join(v.get('critique','') for v in steps)
    if (old['stages']['b1']['score']['iou_paper_normalized']-old['stages']['final']['score']['iou_paper_normalized']>.08 or
            any(v.get('reverted_worse_silhouette') for v in new['harness_trace']['vis_trace'])):
        return 'visual_edit_regression','Old B1-to-final geometry regression or new silhouette gate reverted an edit.'
    if not before['score']['valid_single'] or any(v.get('reverted_multi_solid') for v in steps):
        return 'topology_confusion','Source lacked a valid single solid or a multi-solid edit was reverted.'
    if re.search(r'\b(hole|bore|slot|cut|recess|notch|cavity|pocket)s?\b',crit,re.I) and re.search(r'\.(cut|hole|cutBlind|cutThruAll|cboreHole|cskHole)\s*\(',after['text']):
        return 'boolean_cut_misplaced','Inspector identified a subtractive feature and the selected program contains a cut.'
    if re.search(r'(aspect ratio|proportion|too (?:thin|thick|wide|tall|long|narrow)|width|height|thickness)',crit,re.I):
        return 'bbox_aspect_drift','Inspector named a proportional or bounding-dimension discrepancy.'
    if any(v.get('matched') is True for v in old['harness_trace']['vis_trace']) and before['score']['iou_paper_normalized']<.55:
        return 'inspector_calibration','Old inspector accepted geometry with low measured overlap.'
    if any(v.get('matched') is False for v in steps):
        return 'inspector_calibration','Weak attribution: a visual revise verdict occurred; the individual geometric cause is unresolved.'
    return 'topology_confusion','Weak attribution: structural overlap changed; no specific defect isolated.'


def mine(rows,pairs,before,delta,after):
    seeds=[]; anchors=[]
    for row in rows:
        old,new=(pairs[row['id']][gen] for gen in GENS)
        if any(x['reference_status']!='usable' for x in (old,new)): continue
        b1,final=new['stages']['b1'],new['stages']['final']
        prior=old['stages']['final']
        if any(v['score'].get('status')=='scoring_timeout' for v in (prior,b1,final)): continue
        value=final['score']['iou_paper_normalized']
        if final['truncated'] or not final['score']['valid_single']: continue
        try: code=runtime.extract_code(final['text'])
        except (ValueError,SyntaxError): continue
        record={'id':row['id'],'images':row['images'],'step_path':row['step_path'],'truncated':False,
                'gen000_final':prior['score'],'gen014_b1':b1['score'],'gen014_final':final['score'],
                'final_code':code,'final_text':final['text'],'trace_path':str(RUN/'phase1'/row['id'])}
        prev=prior['score']['iou_paper_normalized']
        mid=b1['score']['iou_paper_normalized']
        if value>=.78 and prev>=.78 and prior['score']['valid_single'] and not prior['truncated']:
            anchors.append(record)
        if value+1e-12<after: continue
        kinds=[]
        if (not prior['score']['valid_single'] or prev<before) and value-prev+1e-12>=delta: kinds.append('A1')
        if mid<before and value-mid+1e-12>=delta: kinds.append('A2')
        if kinds:
            tag,evidence=sim_tag(old,new,kinds[0])
            seeds.append({**record,'types':kinds,'sim_cluster':tag,'sim_evidence':evidence,'sim_tag_method':'trace-derived hypothesis'})
    anchors.sort(key=lambda a:(-min(a['gen000_final']['iou_paper_normalized'],a['gen014_final']['iou_paper_normalized']),a['id']))
    return seeds,anchors


def integrity():
    v=gate_evaluator.verify_readonly_integrity()
    if v['checked_files']!=129 or not (v['all_readonly'] and v['integrity_ok']): raise RuntimeError('Frozen files mismatch')


def main():
    audit=p.read(RUN/'split_audit.json')
    mf=RUN/'phase1_cases.jsonl'
    if audit['status']!='passed' or digest(mf.read_bytes())!=audit['phase1_cases_sha256']: raise RuntimeError('Split audit mismatch')
    rows=[json.loads(s) for s in mf.read_text().splitlines()]
    if len(rows)!=260 or len({r['id'] for r in rows})!=260: raise ValueError('Expected 260 distinct cases')
    for i,r in enumerate(rows):
        if (r['split']!=('dev_evolve' if i<60 else 'dev_mine') or not re.fullmatch(r'[A-Za-z0-9_-]+',r['id']) or
                len(r['images'])!=8 or len(set(r['images']))!=8): raise ValueError('Manifest split or ordered views mismatch')
        for name in [*r['images'],r['step_path']]:
            f=Path(name).resolve()
            if not any(f.is_relative_to(w) for w in (BASE/'datasets/zero_to_cad',BASE/'runs/sim_sft_v1',RSI/'readonly_eval/splits/dev_steps')):
                raise ValueError('Input outside Phase 1 assets')
    integrity()
    p.service_identity(API,MODEL)
    archive={g:{str(f.relative_to(RSI/'archive'/g)):digest(f.read_bytes()) for f in sorted((RSI/'archive'/g).rglob('*'))
                if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc'} for g in GENS}
    signature=p.digest_json({'manifest':audit['phase1_cases_sha256'],'audit':digest((RUN/'split_audit.json').read_bytes()),
        'harness':archive,'runtime':digest(Path(runtime.__file__).read_bytes()),
        'scorer':digest((LEGACY/'cad_worker_a6000.py').read_bytes()),'bridge':digest(Path(bridge.__file__).read_bytes()),
        'driver':digest(Path(__file__).read_bytes()),'transport':digest(Path(transport.__file__).read_bytes()),'helpers':digest(Path(p.__file__).read_bytes()),'model':MODEL,'temperature':0,'max_tokens':12288,'effort':'low'})
    pairs={r['id']:{} for r in rows}
    def cached(row,gen):
        directory=RUN/'phase1'/row['id']/gen
        output=directory/'scored.json'
        if output.exists():
            rec=p.read(output)
            if rec['pin']!=signature or rec['id']!=row['id'] or rec['gen']!=gen: raise ValueError('Scored cache mismatch')
            return rec
        pred=directory/'trajectory.json'
        if pred.exists():
            rec=p.read(pred)
            if rec['pin']!=signature or rec['id']!=row['id'] or rec['gen']!=gen: raise ValueError('Prediction cache mismatch')
        else:
            rec=inference(row,gen,MODEL,directory)
            rec['pin']=signature
            p.save(pred,rec)
        rec={k:v for k,v in rec.items() if k!='events'}
        score_prediction(row,rec,('b0','b1','final'))
        p.save(output,rec)
        return rec
    jobs=[(row,g) for row in rows for g in GENS]
    for attempt in range(3):
        retry=[]
        with cf.ThreadPoolExecutor(max_workers=48) as pool:
            futures={pool.submit(cached,r,g):(r,g) for r,g in jobs}
            for fut in cf.as_completed(futures):
                row,g=futures[fut]
                try: value=fut.result()
                except (transport.ServiceError,bridge.OCCTInfrastructureError) as exc:
                    retry.append((row,g))
                    p.save(RUN/'phase1'/row['id']/g/f'retry-{attempt}.json',{'error':str(exc)[:330]})
                    continue
                pairs[row['id']][g]=value
                p.save(RUN/'phase1_progress.json',{'status':'running','completed_arms':sum(map(len,pairs.values())),
                      'completed_pairs':sum(len(v)==2 for v in pairs.values()),'total_pairs':260,'updated_at':time.time()})
        jobs=retry
        if not jobs: break
    if jobs: raise RuntimeError(f'{len(jobs)} unresolved arms retained for resume')
    thresholds=(.50,.12,.65)
    seeds,anchors=mine(rows,pairs,*thresholds)
    strict=len(seeds)
    if strict<30:
        thresholds=(.55,.10,.60)
        seeds,anchors=mine(rows,pairs,*thresholds)
    # Mining cases and anchors can overlap on the A2 criterion; reserve the anchor cohort
    # only from stable cases not mined as A seeds.
    a_ids={x['id'] for x in seeds}
    anchors=[x for x in anchors if x['id'] not in a_ids][:70]
    integrity()
    dump_lines(RUN/'data_A.jsonl',seeds)
    dump_lines(RUN/'anchors.jsonl',anchors)
    p.save(RUN/'phase1_summary.json',{'status':'completed','n':260,'completed_arms':520,'pin':signature,
        'thresholds':dict(zip(('before_exclusive','minimum_delta','minimum_after'),thresholds)),
        'strict_seeds':strict,'seeds':len(seeds),'anchors':len(anchors),
        'unscorable_truth_ids':[r['id'] for r in rows if any(v['reference_status']!='usable' for v in pairs[r['id']].values())],
        'data_A_sha256':digest((RUN/'data_A.jsonl').read_bytes()),'anchors_sha256':digest((RUN/'anchors.jsonl').read_bytes())})


if __name__=='__main__':
    os.umask(0o077)
    with (RUN/'phase1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()


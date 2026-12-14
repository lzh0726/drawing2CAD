"""Blind CAD-EvoOpt A/B/C search. No reference solids, reference code or measured IoU enter selection."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import fcntl
from functools import lru_cache
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from evo_geometry import dimensions, omit_failing_finish, prescribe, structure

HOME = Path('/data/lzh')
SRC = Path(__file__).resolve().parent
ORIGIN = 'Generate the CadQuery code that reproduces this 3D shape.'
STRATEGIES = [
    '', 'Start with the principal solid envelope. Subtract overlapping tools for the holes, pockets, and slots.',
    'Use a subtractive stock body. Compare thickness, extremal spans and opening axes across all views before cutting.',
    'Drive the main body with its most informative planar cross-section. Choose an extrusion or a revolution supported by the views.',
    'Look for a different profile plane or revolution axis. Form the major sections before adding the small features.',
    'Decompose the body into a base and connected bosses, plates or flanges. Union them before cutting the holes.',
]
TEMPS = [0, .55, .55, .65, .65, .75]
CAD_SLOTS = threading.BoundedSemaphore(20)
MODEL_SLOTS = threading.BoundedSemaphore(24)
LOCKS = [threading.Lock() for _ in range(251)]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as fh:
        fh.write(value if isinstance(value,bytes) else json.dumps(value,ensure_ascii=False,allow_nan=False).encode())
        tmp = fh.name
    os.replace(tmp,path)


def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name,file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=1)
def bridge():
    return load_module('evo_bridge',SRC/'geometry_sandbox/cad_worker_bridge.py')


def execute(code, image_dir):
    cache = image_dir / digest(code.encode())
    pf = cache / 'report.json'
    with LOCKS[int(cache.name[:8],16)%len(LOCKS)]:
        if pf.exists():
            return read(pf)
        with CAD_SLOTS:
            r = bridge().sandbox_run(dict(code=code,exec_render=True,render_views=True,cand_timeout=110),timeout=145)
        report = r.get('report') or {}
        ok = bool(r.get('ok') and report.get('valid_single'))
        out = dict(valid_single=ok,error=str(r.get('error') or ('non_single_solid' if not ok else ''))[:320],
                   cad_lines=r.get('cad_lines') or [],images=[],spans=None)
        if ok:
            pngs = r.get('pngs_b64') or []
            spans = report.get('projection_spans') or []
            if len(pngs)!=8 or len(spans)!=8 or not all(len(x)==2 and min(x)>0 for x in spans):
                raise RuntimeError('Incomplete candidate render or projection spans')
            for i,s in enumerate(pngs):
                path = cache / f'view_{i}.png'
                save(path,base64.b64decode(s,validate=True))
                out['images'].append(str(path))
            out['spans']=spans
        save(pf,out)
        return out


def montage(paths):
    from PIL import Image,ImageOps
    canvas=Image.new('RGB',(1024,512),'white')
    for i,p in enumerate(paths):
        with Image.open(p) as im:
            cell=ImageOps.contain(im.convert('RGB'),(256,256))
            canvas.paste(cell,(256*(i%4)+(256-cell.width)//2,256*(i//4)+(256-cell.height)//2))
    f=io.BytesIO();canvas.save(f,format='PNG')
    return f.getvalue()


@lru_cache(maxsize=160)
def data_url(path):
    raw=Path(path).read_bytes()
    if not raw.startswith(b'\x89PNG\r\n\x1a\n'):
        raise ValueError('Expected ordered PNG views')
    return 'data:image/png;base64,' + base64.b64encode(raw).decode()


@lru_cache(maxsize=1)
def settings(model):
    import sys
    sys.path.insert(0,str(HOME/'sim_sft_v1'))
    import phase1
    folder=phase1.RSI/'archive/gen_014'
    ctx=phase1.Ctx(folder,phase1.API,model,'low',8192)
    system=phase1.runtime.load_harness_module(folder)._build_augmented_system(phase1.p.SYSTEM,ctx)
    return system,ctx.get_helper_preamble() or '',phase1.runtime.extract_code,phase1.API


class Search:
    def __init__(self, opts, weights, tau_sil=0.):
        self.run=Path(opts.run).resolve()
        self.model=opts.model
        self.weights=weights
        if not 0 <= tau_sil <= 1: raise ValueError('Invalid silhouette tolerance')
        self.tau_sil=tau_sil
        worker_hash=digest((SRC/'geometry_sandbox/cad_worker_a6000.py').read_bytes())
        self.render_cache=HOME/'cache/cad_evoopt_v1/forward'/worker_hash
        import judge_v2
        self.judge=judge_v2
        self.system,self.preamble,self.extract,self.endpoint=settings(opts.model)

    def call(self, row, key, images, prompt, temp):
        dest=self.run/'private_receipts'/row['id']/(key+'.json')
        parts=[{'type':'image','path':str(p)} for p in images]+[{'type':'text','text':prompt}]
        compact=[{'role':'system','content':self.system},{'role':'user','content':parts}]
        seed=int(digest((row['id']+'|'+key).encode())[:8],16) % (2**31-1)
        sign=digest(json.dumps([compact,temp,seed,self.model,8192,'low'],sort_keys=True).encode())
        if dest.exists():
            obj=read(dest)
            if obj['signature']!=sign: raise ValueError('Stale response signature')
        else:
            attached=[{'type':'image_url','image_url':{'url':data_url(str(p))}} for p in images]+parts[-1:]
            payload={'model':self.model,'messages':[compact[0],{'role':'user','content':attached}],
                     'temperature':temp,'seed':seed,'max_tokens':8192,'chat_template_kwargs':{'reasoning_effort':'low'}}
            req=Request(self.endpoint,json.dumps(payload).encode(),{'Content-Type':'application/json'})
            for attempt in range(3):
                try:
                    with MODEL_SLOTS, urlopen(req,timeout=1800) as response:
                        out=json.load(response)
                    break
                except (OSError, TimeoutError) as exc:
                    if attempt==2 or isinstance(exc,HTTPError) and exc.code not in (408,429,500,502,503,504):
                        raise RuntimeError(f'vLLM request failed for {row["id"]}/{key}: {type(exc).__name__}') from None
                    time.sleep(2**attempt)
            choice,=out['choices'];msg=choice['message'];usage=out['usage']
            if out.get('model')!=self.model or choice['finish_reason'] not in ('length','stop') or not (0<=usage['completion_tokens']<=8192):
                raise RuntimeError('Unexpected completion envelope')
            visible=msg.get('content') or ''
            if '<think>' in visible or '</think>' in visible: raise RuntimeError('Parser mixed reasoning and final answer')
            obj=dict(id=row['id'],signature=sign,model=self.model,seed=seed,prompt_messages=compact,
                     reasoning_content=msg.get('reasoning_content') or msg.get('reasoning') or '',
                     content=visible,usage=usage,finish_reason=choice['finish_reason'])
            save(dest,obj)
        try: code=self.extract(obj['content']).strip()
        except (ValueError,SyntaxError): code=''
        if code and self.preamble and '# helpers' not in code:
            code=self.preamble+'\n\n'+code
        return dict(code=code,source_response=str(dest),finish_reason=obj['finish_reason'],
                    completion_tokens=obj['usage']['completion_tokens'],prompt_tokens=obj['usage']['prompt_tokens'],
                    truncated=obj['finish_reason']=='length')

    def inspect(self,row,candidate,allow_finish):
        code=candidate['code']
        if not code: return {**candidate,'valid_single':False,'error':'no_code','judge_score':None}
        obj=execute(code,self.render_cache)
        operation=None
        if allow_finish and not obj['valid_single'] and obj['cad_lines']:
            repaired=omit_failing_finish(code,obj['cad_lines'])
            if repaired:
                alternative=execute(repaired[0],self.render_cache)
                if alternative['valid_single']:
                    code,operation=repaired
                    obj=alternative
        rec={**candidate,'code':code,'valid_single':obj['valid_single'],'error':obj['error'],
             'operations':candidate.get('operations',[])+([{'omitted_failed_finish':operation}] if operation else [])}
        if not obj['valid_single']: return {**rec,'judge_score':None,'sil':None}
        rendered=[Path(p).read_bytes() for p in obj['images']]
        verdict=self.judge.evaluate(row['images'],rendered,self.weights,obj['spans'])
        return {**rec,'judge_score':float(verdict['score']),'views':verdict['views'],'worst_three':verdict['worst_three'],
                'sil':float(verdict['sil']),'rendered':obj['images'],'structure':structure(code)}

    def with_repair(self,row,key,prompt,images,temp,repair=True):
        events=[]
        for attempt in range(3 if repair else 1):
            rec=self.call(row,key if attempt==0 else f'{key}_fix{attempt}', images,prompt,temp if attempt==0 else 0)
            events.append({k:rec[k] for k in ('source_response','prompt_tokens','completion_tokens','truncated')})
            out=self.inspect(row,rec,allow_finish=repair)
            if out['valid_single']: break
            # Fixed cap, fixed source. Do not forward private reasoning or reference geometry.
            prompt=('Repair this CadQuery program from the ordered input views and execution failure. '
                    'Return a complete executable program assigning one solid to result.\nError: '+out['error']
                    +'\nProgram:\n'+rec['code'])
            images=row['images']
        return {**out,'events':events}

    def initial(self,row,k,b0=False):
        # B0 and k0 share the exact same request and raw receipt.
        key=f'a{k}'
        dest=self.run/('B0' if b0 else 'A')/row['id']/f'{key}.json'
        if dest.exists(): return read(dest)
        answer=self.with_repair(row,key,ORIGIN+('\n'+STRATEGIES[k] if k else ''),row['images'],TEMPS[k],not b0)
        save(dest,answer)
        return answer

    def refine(self,row,branch,first,sil_floor):
        current=first
        events=[]
        for iteration in (1,2):
            key=f'b{branch}_{iteration}'
            folder=self.run/'B'/row['id']
            cached=folder/(key+'.json')
            if cached.exists():
                got=read(cached)
            else:
                images=[folder/(key+'_'+s+'.png') for s in ('original','candidate','overlay')]
                save(images[0],montage(row['images']))
                save(images[1],montage(current['rendered']))
                save(images[2],self.judge.overlay(row['images'],[Path(p).read_bytes() for p in current['rendered']]))
                weak=[{'view_1_based':i+1,'aspect_error':current['views'][i]['aspect_error'],
                       'edge_recall':current['views'][i]['edge_recall']} for i in current['worst_three']]
                prompt=('The three 8-view grids are ordered target, candidate and aligned difference. '
                        'Blue means missing material, red excess, yellow mismatched internal edges. '
                        'Preserve matched views. Repair discrepancies supported by multiple views. '
                        'Return the whole CadQuery program assigning one solid to result. '
                        'Weakest views: '+json.dumps(weak)+'\nCurrent program:\n'+current['code'])
                trial=self.with_repair(row,key,prompt,images,0)
                accepted=accept_b(current,trial,sil_floor)
                got={'accepted':accepted,'candidate':trial}
                save(cached,got)
            trial=got['candidate']
            events.extend(trial['events'])
            if got['accepted']: current=trial
        return current,events

    def tune(self,row,first,sil_floor):
        original=first['code']
        helper=len((self.preamble+'\n\n').splitlines()) if self.preamble and original.startswith(self.preamble+'\n\n') else 0
        params=dimensions(original,helper)
        current=first
        values={}
        trials=[]
        seen={original}
        def probe(index,value):
            nonlocal current,values
            if len(trials)>=32: return
            proposed={**values,index:value}
            code=prescribe(original,proposed,helper)
            if code in seen: return
            seen.add(code)
            adjusted=self.inspect(row,{**first,'code':code},allow_finish=False)
            accepted=(adjusted['valid_single'] and adjusted['judge_score']>current['judge_score']+.002
                      and adjusted['sil']>=max(sil_floor,first['sil']-.015,current['sil']-.015))
            trials.append(dict(parameter=params[index][2],value=value,judge_score=adjusted['judge_score'],sil=adjusted.get('sil'),
                               accepted=accepted,valid_single=adjusted['valid_single'],code_sha256=digest(code.encode())))
            if accepted: current,values=adjusted,proposed
        for index,(_,base,_) in enumerate(params[:3]):
            for factor in (.75,.85,.92,1.08,1.18,1.30): probe(index,base*factor)
        # Alternate the directions and distribute the leftover evaluations between step sizes.
        for width,until in ((.10,25),(.04,32)):
            for index,(_,base,_) in enumerate(params):
                center=values.get(index,base)
                for direction in (-1,1):
                    if len(trials)>=until: break
                    probe(index,center*(1+width*direction))
        current={**current,'operations':first.get('operations',[])+[
            {'parameter':params[k][2],'old':params[k][1],'new':v} for k,v in sorted(values.items())]}
        return current,trials


def accept_b(current,trial,sil_floor):
    return (trial['valid_single'] and trial['judge_score']>current['judge_score']+.003
            and trial['sil']>=max(sil_floor,current['sil']-.02)
            and all(b['score']>a['score']-.05 for a,b in zip(current['views'],trial['views'])))


def rank_key(rec):
    return -rec['judge_score'],digest(rec['code'].strip().encode())


def pick(items,tau_sil=0.):
    valid=[x for x in items if x['valid_single']]
    if not valid: return []
    floor=max(x['sil'] for x in valid)-tau_sil
    ranked=sorted((x for x in valid if x['sil']>=floor),key=rank_key)
    branches=[]
    for rec in ranked:
        if all(rec['structure']!=p['structure'] for p in branches):
            branches.append(rec)
        if len(branches)==2: break
    return branches


def seal_case(search,stage,row,stage_a=None):
    dest=search.run/stage/row['id']/'winning.json'
    if dest.exists(): return read(dest)['winner']
    if stage in ('A','B0'):
        records=stage_a if stage_a else [search.initial(row,0,True)]
        branches=pick(records,search.tau_sil)
        chosen=branches[0] if branches else records[0]
        events=[e for x in records for e in x['events']]
        auxiliary={'branches':branches}
        if stage=='A' and branches:
            auxiliary['sil_floor']=max(max(x['sil'] for x in records if x['valid_single'])-search.tau_sil,
                                       chosen['sil']-.02)
    else:
        earlier='A' if stage=='B' else 'B'
        prev=read(search.run/earlier/row['id']/'winning.json')
        chosen=prev['winner']
        events=list(prev['all_events'])
        auxiliary={}
        if stage=='B' and chosen['valid_single']:
            floor=prev['sil_floor']
            auxiliary['sil_floor']=floor
            refined=[chosen]
            for i,branch in enumerate(prev['branches']):
                trial,extra=search.refine(row,i,branch,floor)
                events.extend(extra)
                if accept_b(chosen,trial,floor): refined.append(trial)
            chosen=min(refined,key=rank_key)
        elif stage=='C' and chosen['valid_single']:
            chosen,auxiliary['parameter_trials']=search.tune(row,chosen,prev['sil_floor'])
    win={**chosen,'id':row['id'],'total_prompt_tokens':sum(x['prompt_tokens'] for x in events),
         'total_completion_tokens':sum(x['completion_tokens'] for x in events),'llm_calls':len(events),
         'any_truncated':any(x['truncated'] for x in events),'case_file':str(dest)}
    save(dest,{'stage':stage,'winner':win,'all_events':events,**auxiliary})
    return win


def main():
    parser=argparse.ArgumentParser()
    for key in ('manifest','run','model','weights'): parser.add_argument('--'+key,required=True)
    parser.add_argument('--stage',choices=['A','B','C','B0'],required=True)
    opt=parser.parse_args()
    os.umask(0o077)
    audit=read(opt.weights)
    if not audit.get('gate_passed'): raise RuntimeError('VISTA calibration gate not passed')
    manifest=Path(opt.manifest); rows=[json.loads(s) for s in manifest.read_text().splitlines() if s.strip()]
    if not rows or len({r['id'] for r in rows})!=len(rows): raise ValueError('Empty or duplicate input IDs')
    for r in rows:
        if set(r)-{'id','images','image_paths'} or not re.fullmatch(r'[A-Za-z0-9_-]+',r['id']):
            raise ValueError('Blind manifest accepts only id and ordered images')
        r['images']=r.get('images') or r.get('image_paths')
        if len(r['images'])!=8 or len(set(r['images']))!=8: raise ValueError('Expected eight unique views')
        for fn in r['images']:
            path=Path(fn).resolve()
            path.relative_to(HOME)
            if path.is_relative_to(HOME/'holdout') or path.suffix.lower()!='.png': raise ValueError('Unexpected image path')
    search=Search(opt,audit['weights'],audit['tau_sil'])
    if not search.run.is_relative_to(HOME/'runs/cad_evoopt_v1'): raise ValueError('Unexpected run destination')
    search.run.mkdir(parents=True,exist_ok=True)
    protocol={'model':opt.model,'manifest':digest(manifest.read_bytes()),'weights':digest(Path(opt.weights).read_bytes()),
              'search':digest(Path(__file__).read_bytes()),'geometry':digest((SRC/'evo_geometry.py').read_bytes()),
              'judge':digest(Path(search.judge.__file__).read_bytes()),'worker':digest((SRC/'geometry_sandbox/cad_worker_a6000.py').read_bytes())}
    protocol_file=search.run/'blind_protocol.json'
    with (search.run/'search.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if protocol_file.exists() and read(protocol_file)!=protocol: raise RuntimeError('Run protocol changed')
        save(protocol_file,protocol)
        # Allow OCCT workers and generation requests to overlap without consuming one another's slots.
        with ThreadPoolExecutor(max_workers=20 if opt.stage=='C' else 44) as pool:
            if opt.stage=='A':
                pairs=[(r,k) for r in rows for k in range(6)]
                outputs=list(pool.map(lambda pair:search.initial(*pair),pairs))
                sealed=[seal_case(search,'A',r,outputs[i*6:i*6+6]) for i,r in enumerate(rows)]
            else:
                sealed=list(pool.map(lambda r:seal_case(search,opt.stage,r),rows))
        keys=('id','case_file','code','valid_single','source_response','finish_reason','truncated','prompt_tokens',
              'completion_tokens','total_prompt_tokens','total_completion_tokens','llm_calls','any_truncated','judge_score','sil','operations')
        save(search.run/opt.stage/'sealed.json',{'stage':opt.stage,'model':opt.model,'rows':[
            {k:r.get(k) for k in keys} for r in sealed]})
        print('sealed',opt.stage,len(sealed),flush=True)


if __name__=='__main__':
    main()

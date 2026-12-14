"""One official 2B response per fixed test item, only after successful system confirmation."""
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from bench_manifest import RUN, digest, lines, publish, read, write
from iter107_public import MODEL, CACHE, OUT as ASSETS, REV, SHA, verify

F=RUN/'final500_abc'
E=RUN/'iteration2/final500_pose_resume'
O=E.parent/'public_2b_fixed'
TEXT=CACHE.parent/'messages.json'
PROMPT_SHA='c88691ab6012b1ac939ce98ef317ad04c878601369c9751aac568ff10892eecc'
BATCH=16


def pin(path,value):
    write(path,json.dumps(value,sort_keys=True,allow_nan=False).encode(),immutable=True)


def state(phase,**more):
    publish(O/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],**more))


def official_prompt():
    from transformers import AutoProcessor
    assert digest(TEXT)=='644142ee6d932b2def64f23c7a84236237e7aab2ce8d447a49e64b768e5360e9'
    system,user=read(TEXT)
    proc=AutoProcessor.from_pretrained(str(CACHE),trust_remote_code=False,local_files_only=True)
    content=[dict(type='image') for _ in range(8)]+[dict(type='text',text=user)]
    t=proc.apply_chat_template([dict(role='system',content=system),dict(role='user',content=content)],
                               tokenize=False,add_generation_prompt=True)
    assert hashlib.sha256(t.encode()).hexdigest()==PROMPT_SHA and t.count('<|image_pad|>')==8
    assert proc.tokenizer.eos_token_id==151645 and not read(CACHE/'generation_config.json').get('do_sample',False)
    return t


def rows_from_images():
    plan=read(O/'protocol.json')
    assert plan['images_sha256']==digest(F/'images.jsonl') and plan['views']==digest(E/'view_lock.json')
    data=lines(F/'images.jsonl')
    views=read(E/'view_lock.json')
    assert len(data)==len(views)==500 and {r['id'] for r in data}==views.keys()
    for r in data:
        assert set(r)=={'id','images'} and re.fullmatch('[0-9a-zA-Z_-]+',r['id']) and len(r['images'])==8
        for k,name in enumerate(r['images']):
            assert Path(name).resolve()==F/'views'/f"{r['id']}_{k}.png"
        assert [digest(Path(p)) for p in r['images']]==views[r['id']]
    return data


def extract(text):
    # A single fenced block may omit prose. Never choose between multiple snippets or repair source.
    match=re.fullmatch(r'\s*```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n```\s*',text,re.I|re.S)
    return match[1] if match and '```' not in match[1] else text


def record(sid,out,key):
    assert len(out.outputs)==1 and out.finished
    result=out.outputs[0]
    assert result.finish_reason in ('stop','length') and len(result.token_ids)<=4096
    cut=result.finish_reason=='length'
    assert len(out.prompt_token_ids)==584
    return dict(id=sid,protocol=key,code=extract(result.text),truncated=cut,any_truncated=cut,
        response_sha256=hashlib.sha256(result.text.encode()).hexdigest(),
        total_prompt_tokens=len(out.prompt_token_ids),total_completion_tokens=len(result.token_ids))


def generate(rows,key):
    from PIL import Image
    from vllm import LLM,SamplingParams
    prompt=official_prompt()
    llm=LLM(model=str(CACHE),dtype='bfloat16',load_format='safetensors',trust_remote_code=False,
        tensor_parallel_size=1,max_model_len=8192,max_num_seqs=BATCH,seed=42,
        gpu_memory_utilization=.55,limit_mm_per_prompt={'image':8},disable_log_stats=True)
    cfg=SamplingParams(temperature=0,max_tokens=4096,n=1)
    for start in range(0,500,BATCH):
        group=[r for r in rows[start:start+BATCH] if not (O/'responses'/(r['id']+'.json')).exists()]
        if not group:continue
        batch=[]
        for row in group:
            images=[]
            for f in row['images']:
                with Image.open(f) as im:
                    assert im.size==(256,256)
                    images.append(im.convert('RGB'))
            batch.append(dict(prompt=prompt,multi_modal_data={'image':images}))
        outs=llm.generate(prompts=batch,sampling_params=cfg,use_tqdm=False)
        for r,out in zip(group,outs,strict=True):
            pin(O/'responses'/(r['id']+'.json'),record(r['id'],out,key))
        state('generate',n=min(start+BATCH,500))


def check_assets():
    assert read(ASSETS/'state.json')['phase']=='completed'
    assets=read(ASSETS/'report.json')
    assert assets['sha256']==SHA and assets['revision']==REV and assets['name']==MODEL
    assert assets['script']==digest(Path('iter107_public.py'))
    verify(CACHE/'model.safetensors')


def seal(data,key):
    rows=[]
    for r in data:
        item=read(O/'responses'/(r['id']+'.json'))
        assert item['id']==r['id'] and item['protocol']==key and item['total_prompt_tokens']==584
        assert 0<=item['total_completion_tokens']<=4096 and item['truncated']==item['any_truncated']
        rows.append(item)
    assert key==digest(O/'protocol.json') and len(rows)==500
    pin(O/'C/sealed.json',dict(stage='C',model=MODEL,rows=rows))
    pin(O/'prediction_lock.json',dict(protocol_sha256=key,sealed_sha256=digest(O/'C/sealed.json')))


def run():
    import iter111_audit
    proof=iter111_audit.audit()
    assert proof['target'] and proof['candidate']>=.70 and proof['n']==500
    check_assets()
    src=read(E/'protocol.json')
    assert src['source_protocol_sha256']==digest(F/'protocol.json')
    files=['iter107_fixed','iter107_public','iter107_score','iter24_audit','iter109_audit','iter111_audit',
           'score_final500','iter3_final_score','iter4_public_ids']
    pin(O/'protocol.json',dict(model=MODEL,revision=REV,weights=SHA,n=500,experiment=proof['summary'],
        refs_sha256=src['refs_sha256'],images_sha256=read(F/'protocol.json')['images_sha256'],views=src['views'],
        prompt_sha256=PROMPT_SHA,model_card='https://huggingface.co/'+MODEL+'/blob/'+REV+'/README.md',
        assets=digest(ASSETS/'report.json'),scripts={n+'.py':digest(Path(n+'.py')) for n in files},
        versions={t:importlib.metadata.version(t) for t in ('vllm','transformers','torch')},
        budget=4096,samples=1,temperature=0,seed=42,engine='vLLM BF16',repairs=0,
        caveat='490 IDs shared with the 1M training split. No retrieval or editing for the public model.'))
    key=digest(O/'protocol.json')
    data=rows_from_images()
    if not (O/'prediction_lock.json').exists():
        state('generate',n=len(list((O/'responses').glob('*.json'))))
        subprocess.run([sys.executable,'-B',__file__,'infer',key],check=True,
                       stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    seal(data,key)
    state('score')
    import iter107_score
    result=iter107_score.evaluate()
    pin(O/'summary.json',result)
    state('completed',summary=digest(O/'summary.json'))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    os.umask(0o077)
    os.environ.update(VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',HF_HUB_OFFLINE='1',VLLM_WORKER_MULTIPROC_METHOD='spawn')
    if len(sys.argv)>1:
        assert sys.argv[1]=='infer' and sys.argv[2]==digest(O/'protocol.json')
        assert read(E/'state.json')['target'] and read(E/'state.json')['phase']=='completed'
        assert read(O/'protocol.json')['experiment']==digest(E/'summary.json')
        gpu=os.environ['CUDA_VISIBLE_DEVICES']
        assert re.fullmatch('[0-3]',gpu)
        check=['nvidia-smi','-i',gpu]
        assert not subprocess.check_output(check+['--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        assert int(subprocess.check_output(check+['--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))>42*1024
        assert not (O/'prediction_lock.json').exists()
        try:
            generate(rows_from_images(),sys.argv[2])
        except Exception as exc:
            import traceback
            frames=[(Path(f.filename).name,f.lineno) for f in traceback.extract_tb(exc.__traceback__)[-5:]]
            publish(O/'failure.json',dict(reason=type(exc).__name__,frames=frames,
                completed=len(list((O/'responses').glob('*.json')))))
            raise SystemExit(1) from None
    else:
        assert O.resolve()==O and all((O/k).resolve()==O/k for k in ('C','scores','responses','lock'))
        O.mkdir(exist_ok=True)
        with (O/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (O/'summary.json').exists():
                try:
                    state('verify')
                    run()
                except Exception as e:
                    state('attention_required',reason=type(e).__name__)
                    raise SystemExit(1) from None

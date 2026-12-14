"""Encode the exact eight-view RFT conversation; supervise assistant code and final EOS."""
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch
from PIL import Image
from transformers import AutoProcessor

BASE = Path('/data/lzh')
MODEL = Path('/data/models/Qwen4-35B-A3B')
ARM = os.environ.get('SIM_ARM', 'sim')
if ARM not in ('sim','rand'): raise ValueError('Invalid experiment arm')
ROOT = BASE/'runs/sim_sft_v1'
RUN = ROOT/'training'/ARM
TRAIN_FILE = ROOT/f'sft_{ARM}.jsonl'
MAX_TOKENS = 8192


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf8', dir=path.parent, delete=False) as f:
        json.dump(value, f, allow_nan=False, indent=2)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def file_sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def processor():
    return AutoProcessor.from_pretrained(str(MODEL), trust_remote_code=True, local_files_only=True)


def encode(row, proc, *, max_length=MAX_TOKENS):
    msgs = copy.deepcopy(row['messages'])
    if [m['role'] for m in msgs] != ['system','user','assistant'] or len(row['images']) != 8:
        raise ValueError('Expected system/user/assistant and eight ordered views')
    visual = [v for v in msgs[1]['content'] if v['type']=='image']
    if len(visual)!=8:
        raise ValueError('Expected eight input placeholders')
    for part, path in zip(visual,row['images'],strict=True):
        with Image.open(path) as im:
            part['image'] = im.convert('RGB')
    ans = msgs[-1]['content'].strip()
    if not ans:
        raise ValueError('Empty assistant reply')
    batch = proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors='pt',
                add_generation_prompt=False, reasoning_effort='low')
    ids = batch['input_ids'][0]
    if ids.numel()>max_length:
        return None, {'tokens':ids.numel(),'reason':'over_length'}
    truth = proc.tokenizer.encode(ans, allow_special_tokens=False)
    eos = proc.tokenizer.eos_token_id
    end = int(torch.where(ids==eos)[0][-1])
    start = end-len(truth)
    if not truth or start<1 or ids[start:end].tolist()!=truth:
        raise ValueError('Assistant body does not match the expected output tokens before EOS')
    if batch['image_grid_thw'].shape[0]!=8:
        raise ValueError('Model processor dropped an input view')
    labels = torch.full_like(batch['input_ids'],-100)
    labels[0,start:end+1] = ids[start:end+1]
    batch['labels'] = labels
    return dict(batch), {'tokens':ids.numel(),'supervised_tokens':len(truth)+1}


def prepare():
    src=TRAIN_FILE
    manifest=RUN/'prepared_train.json'
    before=file_sha(src)
    if manifest.exists():
        rec=json.loads(manifest.read_text())
        if before==rec['dataset_sha256'] and rec['format_sha256']==file_sha(__file__):
            return rec
        raise RuntimeError('Existing training manifest points to a different dataset/encoder')
    proc=processor()
    usable,excluded=[],[]
    with src.open() as f:
        for index,line in enumerate(f):
            row=json.loads(line)
            batch,stat=encode(row,proc)
            record={'index':index,'id':row['id'],'candidate_index':row.get('candidate_index',0),**stat}
            (usable if batch is not None else excluded).append(record)
    if excluded: raise RuntimeError('Length admission must precede matching experiment arms')
    if before!=file_sha(src) or not usable:
        raise RuntimeError('Training data changed or all examples exceeded the sequence budget')
    rec={'dataset_sha256':before,'format_sha256':file_sha(__file__),'usable':usable,'excluded':excluded,
         'max_seq_len':MAX_TOKENS,'supervision':'assistant body and final eos only'}
    save_json(manifest,rec)
    return rec


if __name__=='__main__':
    rec=prepare()
    print('admitted',len(rec['usable']),'excluded_over_length',len(rec['excluded']))


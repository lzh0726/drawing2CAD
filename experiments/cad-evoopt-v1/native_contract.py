"""Prepare Qwen's native assistant span using the deployment template and ordered views."""
import copy
import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT = Path('/data/lzh/runs/cad_evoopt_v1')
MODEL = Path('/data/models/Qwen4-35B-A3B')
RUN = ROOT / 'training'
TRAIN_FILE = ROOT / 'sft_evo_v2.jsonl'


def file_sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf8', dir=path.parent, delete=False) as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def processor():
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(str(MODEL), trust_remote_code=True, local_files_only=True)


def encode(row, proc, max_length=8192):
    import torch
    from PIL import Image

    messages = copy.deepcopy(row['messages'])
    answer = messages[-1]
    if [m['role'] for m in messages] != ['system', 'user', 'assistant']:
        raise ValueError('Unexpected SFT roles')
    reasoning, body = answer['reasoning_content'], answer['content']
    if not isinstance(reasoning, str) or not reasoning.strip() or not body.strip():
        raise ValueError('Missing native reasoning or answer')
    if any(tag in item for tag in ('<think>', '</think>', '<|im_end|>', '<|im_start|>') for item in (reasoning, body)):
        raise ValueError('Unexpected raw control delimiter in assistant fields')
    media = [p for p in messages[1]['content'] if p['type'] == 'image']
    if len(media) != 8 or len(row['images']) != 8:
        raise ValueError('Expected eight images in the B0 input')
    for part, filename in zip(media, row['images'], strict=True):
        with Image.open(filename) as im:
            part['image'] = im.convert('RGB')
    opts = dict(tokenize=True, return_dict=True, return_tensors='pt', reasoning_effort='low')
    prefix = proc.apply_chat_template(messages[:-1], add_generation_prompt=True, **opts)
    full = proc.apply_chat_template(messages, add_generation_prompt=False, **opts)
    prefix_ids = prefix['input_ids'][0]
    ids = full['input_ids'][0]
    if prefix['image_grid_thw'].shape[0] != 8 or not torch.equal(full['image_grid_thw'], prefix['image_grid_thw']):
        raise ValueError('Multimodal routing mismatch')
    if not torch.equal(prefix_ids, ids[:len(prefix_ids)]):
        raise ValueError('Assistant prefix differs from deployment')
    tok = proc.tokenizer
    start_id, close_id = (tok.convert_tokens_to_ids(t) for t in ('<think>', '</think>'))
    if prefix_ids[-1].item() != start_id:
        raise ValueError('Inference prefix must prefill the native opening tag')
    suffix = ids[len(prefix_ids):]
    boundaries = torch.where(suffix == close_id)[0]
    end = torch.where(suffix == tok.eos_token_id)[0]
    if len(boundaries) != 1 or len(end) != 1 or not 0 < int(boundaries[0]) < int(end[0]) - 1:
        raise ValueError('Invalid native reasoning and answer boundaries')
    close, stop = int(boundaries[0]), int(end[0])
    raw = tok.decode(suffix[:close].tolist(), skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if raw.strip() != reasoning.strip():
        raise ValueError('Native reasoning failed tokenizer round-trip')
    visible = tok.decode(suffix[close+1:stop].tolist(), skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if visible.strip() != body.strip():
        raise ValueError('Assistant code failed tokenizer round-trip')
    if len(ids) > max_length:
        return None, {'tokens': len(ids), 'reason': 'over_length'}
    labels = torch.full_like(full['input_ids'], -100)
    labels[0, len(prefix_ids):len(prefix_ids)+stop+1] = suffix[:stop+1]
    full['labels'] = labels
    return dict(full), {'tokens': len(ids), 'supervised_tokens': stop+1, 'native_reasoning_tokens': close}

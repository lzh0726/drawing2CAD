"""Qwen4 BF16 LoRA. The fixed PLE table is looked up by exact native shard/row."""
from contextlib import ExitStack
import json
import re

from accelerate import init_empty_weights
from peft import LoraConfig, get_peft_model
from safetensors import safe_open
import torch
from torch import nn
from transformers import AutoConfig,Qwen4MoeForConditionalGeneration

from rft_data_contract import MODEL, RUN, save_json

TARGET=re.compile(r'model\.language_model\.layers\.\d+\.(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj))')
PLE='model.language_model.layers.1.ple.ple_embedding.ngram_embedding'


class FrozenPLE(nn.Module):
    def __init__(self,parts,expected_shape):
        super().__init__()
        self.parts=tuple(parts)
        self.rows=torch.tensor([p.shape[0] for p in parts], dtype=torch.int64)
        if (self.rows.sum().item(),parts[0].shape[1])!=tuple(expected_shape):
            raise ValueError('PLE row totals differ from HF model')
        if any(p.device.type!='cpu' or p.dtype!=torch.bfloat16 or p.shape[1]!=expected_shape[1] for p in parts):
            raise ValueError('Unexpected PLE weight layout')
        self.ends=self.rows.cumsum(0)

    @property
    def weight(self):
        # HF uses only weight.device here. The native shards stay mapped in CPU memory.
        return self.parts[0]

    def forward(self,ids):
        flat=ids.contiguous().view(-1)
        partition=torch.bucketize(flat,self.ends,right=True)
        order=partition.argsort()
        sorted_rows=flat[order]
        ids_per_shard=torch.bincount(partition,minlength=len(self.parts)).tolist()
        output=torch.empty((len(flat),self.parts[0].shape[1]),dtype=self.parts[0].dtype)
        position=0
        offset=0
        for shard,count,rows in zip(self.parts,ids_per_shard,self.rows.tolist(),strict=True):
            if count:
                window=slice(position,position+count)
                output.index_copy_(0,order[window],shard.index_select(0,sorted_rows[window]-offset))
                position+=count
            offset+=rows
        return output.reshape(*ids.shape,-1)


def build_model(*, metadata_only=False):
    cfg=AutoConfig.from_pretrained(MODEL,local_files_only=True)
    cfg.text_config.use_cache=False
    with init_empty_weights(include_buffers=False):
        model=Qwen4MoeForConditionalGeneration(cfg)
    model.requires_grad_(False)
    targets=[name for name,layer in model.named_modules() if isinstance(layer,nn.Linear) and TARGET.fullmatch(name)]
    expected={f'model.language_model.layers.{i}.{group}.{name}'
              for i,kind in enumerate(cfg.text_config.layer_types)
              for group,names in (('mlp.shared_expert',['gate_proj','up_proj','down_proj']),
                  (('self_attn',['q_proj','k_proj','v_proj','o_proj']) if kind in ('full_attention','indexed_attention')
                   else ('linear_attn',['in_proj_qkv','in_proj_z','in_proj_a','in_proj_b','out_proj'])))
              for name in names}
    if set(targets)!=expected: raise RuntimeError('Target-module configuration does not match named_modules')
    index=json.loads((MODEL/'model.safetensors.index.json').read_text())['weight_map']
    absent={name for name,_ in model.named_parameters() if name not in index}
    if absent!={PLE+'.weight'}: raise RuntimeError(f'Unexpected model/checkpoint mapping: {absent}')
    shards=[f'{PLE}.shard_{i}.weight' for i in range(cfg.text_config.split_ngram_parts)]
    unused=set(index)-set(model.state_dict())-set(shards)
    if not all(k.startswith('mtp.') for k in unused): raise RuntimeError('Unrecognized source weight')
    rec={'targets':targets,'target_count':len(targets),
         'routed_experts':cfg.text_config.num_experts,'native_ple_shards':len(shards),'ignored_mtp_tensors':len(unused),
         'ple_shape':list(model.get_submodule(PLE).weight.shape),
         'lora_parameters':sum(32*(m.out_features+m.in_features) for n,m in model.named_modules() if n in expected)}
    if metadata_only: return rec
    with ExitStack() as stack:
        files={name:stack.enter_context(safe_open(str(MODEL/name),framework='pt',device='cpu'))
               for name in sorted(set(index.values()))}
        def read(key): return files[index[key]].get_tensor(key)
        expected_shape=model.get_submodule(PLE).weight.shape
        model.set_submodule(PLE,FrozenPLE([read(k) for k in shards],expected_shape))
        for name,param in list(model.named_parameters()):
            t=read(name)
            if t.shape!=param.shape or t.dtype!=torch.bfloat16: raise ValueError(name)
            parent,leaf=name.rsplit('.',1)
            setattr(model.get_submodule(parent),leaf,nn.Parameter(t,requires_grad=False))
        for name,buff in model.named_buffers():
            if name in index: buff.copy_(read(name))
    lc=LoraConfig(r=32,lora_alpha=64,lora_dropout=.05,target_modules=targets,bias='none',
                  task_type='CAUSAL_LM',base_model_name_or_path=str(MODEL))
    wrapped=get_peft_model(model,lc,autocast_adapter_dtype=False)
    n=0
    for name,param in wrapped.named_parameters():
        if param.requires_grad:
            if not re.search(r'\.lora_[AB]\.default\.weight$',name):
                raise RuntimeError(f'Unexpected trainable weight {name}')
            param.data=param.data.to(torch.bfloat16)
            n+=param.numel()
    if n!=rec['lora_parameters']: raise RuntimeError('Unexpected LoRA size')
    wrapped.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    return wrapped,rec


if __name__=='__main__':
    rec=build_model(metadata_only=True)
    save_json(RUN/'prep/module_audit.json',rec)
    print({k:v for k,v in rec.items() if k!='targets'})


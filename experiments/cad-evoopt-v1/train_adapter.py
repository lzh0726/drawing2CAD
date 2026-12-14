"""Four-rank BF16 FSDP2 training. Smoke and resumed run use one global step schedule."""
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.nn.functional as F
from peft import get_peft_model_state_dict
from safetensors.torch import save_file
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.utils.checkpoint import checkpoint

from native_contract import TRAIN_FILE, ROOT, RUN, MODEL, processor, encode, save_json, file_sha
sys.path.append('/data/lzh/sim_sft_v1')
import sim_model

sim_model.RUN = RUN
build_model = sim_model.build_model

SEED=42
LR=8e-6
ACCUM=4
WORLDSIZE=4


class SFT(nn.Module):
    def __init__(self, adapter):
        super().__init__()
        self.adapter=adapter

    def forward(self, batch):
        base=self.adapter.get_base_model()
        labels=batch['labels'][0,1:]
        keep=labels.ne(-100)
        out=base.model(**{k:v for k,v in batch.items() if k!='labels'},use_cache=False,return_dict=True)
        hidden=out.last_hidden_state[0,:-1][keep]
        targets=labels[keep]
        # Recompute small vocabulary-head chunks on backward, avoiding a full
        # [8192,248320] FP32 logits allocation while preserving exact CE.
        def loss_chunk(features, truth):
            return F.cross_entropy(base.lm_head(features).float(),truth,reduction='sum')
        losses=[checkpoint(loss_chunk,h,y,use_reentrant=False)
                for h,y in zip(hidden.split(128),targets.split(128),strict=True)]
        return torch.stack(losses).sum()


class DevicePeak:
    def __init__(self,device):
        self.device=device
        self.stop=threading.Event()
        self.peak=0
        self.error=None
        self.thread=threading.Thread(target=self.watch,daemon=True)
        self.thread.start()

    def watch(self):
        try:
            while not self.stop.is_set():
                self.peak=max(self.peak,torch.cuda.device_memory_used(self.device))
                self.stop.wait(0.2)
        except Exception as exc:
            self.error=repr(exc)

    def get(self):
        if self.error: raise RuntimeError('GPU memory sampler failed: '+self.error)
        return max(self.peak,torch.cuda.max_memory_reserved(self.device),
                   torch.cuda.device_memory_used(self.device))/(1024**3)


def shard(adapter):
    model=SFT(adapter)
    base=adapter.get_base_model()
    mesh=init_device_mesh('cuda',(WORLDSIZE,))
    policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16,reduce_dtype=torch.float32,
                                cast_forward_inputs=False)
    def wrap(module):
        fully_shard(module,mesh=mesh,reshard_after_forward=True,mp_policy=policy)
    for block in base.model.visual.blocks: wrap(block)
    wrap(base.model.visual)
    for block in base.model.language_model.layers: wrap(block)
    wrap(base.model.language_model.embed_tokens)
    wrap(model)
    return model


def commit(step,model,params,masters,optimizer,contract,rank,device,peak,report,meter,phase):
    directory=RUN/'checkpoints'
    path=directory/f'checkpoint-{step}'
    work=[None]
    if rank==0:
        directory.mkdir(exist_ok=True)
        if path.exists(): raise RuntimeError(f'Checkpoint already exists: {path}')
        work[0]=tempfile.mkdtemp(prefix=f'.writing-{step}-',dir=directory)
    dist.broadcast_object_list(work,src=0)
    stage=Path(work[0])
    torch.save({'optimizer':optimizer.state_dict(),'masters':[p.detach().cpu() for p in masters],
                'parameter_names':[n for n,_ in params], 'global_step':step,
                'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(device)},
               stage/f'rank-{rank}.pt')
    weights={}
    for name,param in params:
        value=param.full_tensor().detach()
        if rank==0: weights[name]=value.cpu().contiguous()
    if rank==0:
        portable=get_peft_model_state_dict(model.adapter,state_dict=weights,save_embedding_layers=False)
        if len(portable)!=len(weights) or any(v.dtype!=torch.bfloat16 for v in portable.values()):
            raise RuntimeError('Incomplete/non-BF16 PEFT checkpoint')
        if not all(torch.isfinite(v).all() for v in portable.values()):
            raise FloatingPointError('Adapter export contains non-finite values')
        if not any(v.count_nonzero().item() for k,v in portable.items() if '.lora_B.' in k):
            raise RuntimeError('No learned LoRA B weights in adapter')
        save_file(portable,str(stage/'adapter_model.safetensors'),metadata={'format':'pt'})
        config=model.adapter.peft_config['default']
        prior=config.inference_mode
        config.inference_mode=True
        config.base_model_name_or_path=str(MODEL)
        config.save_pretrained(stage)
        config.inference_mode=prior
    dist.barrier()
    sampled=torch.tensor([max(peak[rank],meter.get())],device=device)
    all_peaks=[torch.empty_like(sampled) for _ in range(WORLDSIZE)]
    dist.all_gather(all_peaks,sampled)
    peak=[x.item() for x in all_peaks]
    if phase=='smoke' and max(peak)>=42:
        raise RuntimeError(f'Checkpoint export crossed the GPU memory smoke limit: {peak}')
    if rank==0:
        save_json(stage/'checkpoint.json',{'status':'complete','global_step':step,**contract,
                  'adapter_sha256':file_sha(stage/'adapter_model.safetensors'),
                  'peak_gib_per_gpu':peak,'last_step':report})
        os.rename(stage,path)
    dist.barrier()
    return path


def publish(path,phase,contract):
    rec=json.loads((path/'checkpoint.json').read_text())
    if not all(rec.get(k)==v for k,v in contract.items()):
        raise RuntimeError('Checkpoint and run contract differ')
    is_smoke=phase=='smoke'
    dest=RUN/'smoke_adapter' if is_smoke else ROOT/'adapter_evo_v2'
    if not dest.exists():
        temp=Path(tempfile.mkdtemp(prefix='.publishing-',dir=RUN))
        for name in ('adapter_config.json','adapter_model.safetensors'):
            os.link(path/name,temp/name)
        os.rename(temp,dest)
    if rec['adapter_sha256']!=file_sha(dest/'adapter_model.safetensors'): raise RuntimeError('Adapter mismatch')
    save_json(RUN/('smoke_training.json' if is_smoke else 'training_complete.json'),
              {**rec,'status':'passed','epochs':2,'phase':phase})


def main(phase):
    rank=int(os.environ['RANK'])
    device=int(os.environ['LOCAL_RANK'])
    if int(os.environ['WORLD_SIZE'])!=WORLDSIZE: raise RuntimeError('Exactly four GPUs are required')
    torch.cuda.set_device(device)
    dist.init_process_group('nccl',timeout=timedelta(minutes=40))
    torch.cuda.reset_peak_memory_stats(device)
    meter=DevicePeak(device)
    data_path=TRAIN_FILE
    source=[json.loads(line) for line in data_path.read_text().splitlines() if line]
    admitted=json.loads((RUN/'prepared_train.json').read_text())
    records=admitted['usable']
    N=len(records)
    epoch_steps=math.ceil(N/(WORLDSIZE*ACCUM))
    total=2*epoch_steps
    contract={'dataset_sha256':file_sha(data_path),'manifest_sha256':file_sha(RUN/'prepared_train.json'),
              'world_size':WORLDSIZE,'total_steps':total,'r':16,'alpha':32,'dropout':.05,'lr':LR,
              'seed':42,'n_train_actual':N,'accumulation':4,'micro_batch':1,'max_seq_len':8192,
              'weight_decay':.01,'max_grad_norm':1.0,'warmup_ratio':.10,'scheduler':'cosine',
              'sharding':'FSDP2 FULL_SHARD; frozen PLE exact CPU lookup','base_config_sha256':file_sha(MODEL/'config.json')}
    if admitted['dataset_sha256']!=contract['dataset_sha256'] or total<5: raise RuntimeError('Invalid dataset for smoke')
    if phase=='resume':
        gate=json.loads((RUN/'smoke_vllm_load.json').read_text())
        smoke=json.loads((RUN/'smoke_training.json').read_text())
        if gate['status']!='passed' or gate['adapter_sha256']!=smoke['adapter_sha256']:
            raise RuntimeError('Five-step adapter has not passed vLLM loading')
    dest=5 if phase=='smoke' else total
    existing=[]
    for pth in (RUN/'checkpoints').glob('checkpoint-*/checkpoint.json'):
        rec=json.loads(pth.read_text())
        if any(rec.get(k)!=v for k,v in contract.items()): raise RuntimeError('Existing checkpoint contract changed')
        if rec['global_step']<=dest and rec['status']=='complete':
            existing.append((rec['global_step'],pth.parent))
    start,path=max(existing,default=(0,None))
    if phase=='resume' and start<5: raise RuntimeError('Missing five-step state')
    if start==dest:
        if rank==0: publish(path,phase,contract)
        dist.barrier()
        meter.stop.set()
        dist.destroy_process_group()
        return
    proc=processor()
    torch.manual_seed(SEED)
    adapter,meta=build_model()
    config=adapter.peft_config['default']
    trainable=[p for p in adapter.parameters() if p.requires_grad]
    if ((config.r,config.lora_alpha,config.lora_dropout)!=(16,32,.05)
            or sum(p.numel() for p in trainable)!=meta['lora_parameters']
            or any(p.dtype!=torch.bfloat16 for p in trainable)):
        raise RuntimeError('Unexpected BF16 LoRA configuration')
    del trainable
    model=shard(adapter)
    model.train()
    params=sorted((n,p) for n,p in adapter.named_parameters() if p.requires_grad)
    masters=[nn.Parameter(p.to_local().detach().float().clone()) for _,p in params]
    optimizer=torch.optim.AdamW(masters,lr=LR,weight_decay=.01,foreach=False)
    if path:
        ck=torch.load(path/f'rank-{rank}.pt',map_location='cpu',weights_only=True)
        if ck['parameter_names']!=[n for n,_ in params] or ck['global_step']!=start: raise RuntimeError('Shard identity changed')
        with torch.no_grad():
            for (_,p),master,v in zip(params,masters,ck['masters'],strict=True):
                master.copy_(v)
                p.to_local().copy_(master)
        optimizer.load_state_dict(ck['optimizer'])
        torch.set_rng_state(ck['cpu_rng'])
        torch.cuda.set_rng_state(ck['cuda_rng'],device)
        last_peaks=json.loads((path/'checkpoint.json').read_text())['peak_gib_per_gpu']
    else:
        torch.manual_seed(SEED+100+rank)
        last_peaks=[0.]*WORLDSIZE
    n_warm=math.ceil(.10*total)
    order_by_epoch=[torch.randperm(N,generator=torch.Generator().manual_seed(SEED+e)).tolist() for e in range(2)]
    for idx in range(start,dest):
        epoch,within=divmod(idx,epoch_steps)
        group=order_by_epoch[epoch][within*WORLDSIZE*ACCUM:(within+1)*WORLDSIZE*ACCUM]
        # A padded rank computes a zero contribution so all FSDP collectives participate.
        # Each real example is counted exactly once per epoch (no tail duplicates).
        token_total=sum(records[i]['supervised_tokens'] for i in group)
        scale=WORLDSIZE/token_total
        loss_sum=torch.zeros((),device=device)
        for sub in range(ACCUM):
            pos=sub*WORLDSIZE+rank
            real=pos<len(group)
            record=records[group[pos if real else 0]]
            batch,stat=encode(source[record['index']],proc)
            if batch is None or stat['supervised_tokens']!=record['supervised_tokens']:
                raise ValueError('A measured training row changed')
            batch={k:v.to(device) for k,v in batch.items()}
            if 'pixel_values' in batch: batch['pixel_values']=batch['pixel_values'].to(torch.bfloat16)
            # Gradient synchronization every microbatch keeps trainable gradients sharded.
            loss=model(batch)
            (loss*(scale if real else 0.)).backward()
            loss_sum+=loss.detach()*(1 if real else 0)
        norm2=torch.zeros((),device=device,dtype=torch.float32)
        for (_,p),master in zip(params,masters,strict=True):
            if p.grad is None: raise RuntimeError('Trainable LoRA disconnected')
            master.grad=p.grad.to_local().detach().float()
            norm2+=master.grad.square().sum()
            p.grad=None
        dist.all_reduce(norm2)
        dist.all_reduce(loss_sum)
        norm=norm2.sqrt().item()
        avg=(loss_sum/token_total).item()
        if not math.isfinite(norm) or not math.isfinite(avg): raise FloatingPointError(f'Non-finite step {idx+1}')
        coeff=min(1.,1./(norm+1e-6))
        for master in masters: master.grad.mul_(coeff)
        lr=LR*((idx+1)/n_warm if idx<n_warm else .5*(1+math.cos(math.pi*(idx-n_warm)/(total-n_warm))))
        optimizer.param_groups[0]['lr']=lr
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            for (_,p),master in zip(params,masters,strict=True): p.to_local().copy_(master)
        step=idx+1
        peak=torch.tensor([max(meter.get(),last_peaks[rank])],device=device)
        peaks=[torch.empty_like(peak) for _ in range(WORLDSIZE)]
        dist.all_gather(peaks,peak)
        peak_values=[v.item() for v in peaks]
        report={'step':step,'loss':avg,'grad_norm':norm,'lr':lr,'usable_samples':len(group),
                'supervised_tokens':token_total,'peak_gib_per_gpu':peak_values}
        if rank==0:
            with (RUN/'training_steps.jsonl').open('a') as f: f.write(json.dumps(report)+'\n')
        if phase=='smoke' and max(peak_values)>=42: raise RuntimeError(f'Peak GPU memory exceeded smoke gate: {peak_values}')
        if step%50==0 or step==dest:
            path=commit(step,model,params,masters,optimizer,contract,rank,device,peak_values,report,meter,phase)
    if rank==0: publish(path,phase,contract)
    dist.barrier()
    meter.stop.set()
    dist.destroy_process_group()


if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1] not in ('smoke','resume'):raise SystemExit('expected smoke or resume')
    main(sys.argv[1])


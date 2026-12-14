"""Auxiliary check only. Compute an optimistic voxelwise constraint bound."""
import os
from no_retrieval_detail_train import free
assert __name__=="__main__" and __debug__
gpu=free()
assert gpu
os.environ['CUDA_VISIBLE_DEVICES']=gpu[0]
import torch
from no_retrieval_fit64 import load,inputs,cameras,rotate
torch.set_num_threads(3)
torch.cuda.set_per_process_memory_fraction(.45)
with torch.inference_mode():
 net=load("cuda")
 x,y,ids=inputs()
 idx=ids['check']
 t=y[idx].float()/255
 zs=torch.stack([torch.cat([rotate(net(cameras(x[j],k)),k,True) for j in [idx[q:q+10] for q in range(0,len(idx),10)]]) for k in range(4)])
 def sm(x):return x.sum((1,2,3))
 def m(p):return sm(torch.minimum(t,p))/sm(torch.maximum(t,p))
 orig=zs.sigmoid().mean(0)
 score=m(orig); b=sm(orig)/sm(t)
 masks=dict(all=score>-1,good=score>=.78,bad=score<.5,over=b>1.5,under=b<2/3)
 assert abs(score.mean().item()-.80973)<.0002
 out=dict(rows=len(idx),groups={})
 for name,mask in masks.items():
  def av(q):return float(q[mask].double().mean())
  out['groups'][name]=dict(n=int(mask.sum()),before=av(score),before_hard=av(m((orig>=.5).float())))
 for a in [2,4,8,16,32]:
  low=(zs-a).sigmoid().mean(0);high=(zs+a).sigmoid().mean(0)
  best=t.clamp(low,high)
  assert (m(best)+1e-5>=score).all()
  for name,mask in masks.items():
   fp=sm((low-t).relu())[mask].sum()/sm((orig-t).relu())[mask].sum()
   fn=sm((t-high).relu())[mask].sum()/sm((t-orig).relu())[mask].sum()
   out['groups'][name][str(a)]=dict(upper=av(m(best)),fp=float(fp),fn=float(fn))
 import json
 print(json.dumps(out))

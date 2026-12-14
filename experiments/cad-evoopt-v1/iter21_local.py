"""A small CPU-only reranker for three existing programs, using eight paired renderings."""
import numpy as np
import torch
from torch import nn

EPOCHS=14
BATCH=32
SEED=42


class LocalRank(nn.Module):
    def __init__(self,shuffle=False):
        super().__init__()
        perm=torch.arange(1024)
        if shuffle:perm=perm[torch.randperm(1024,generator=torch.Generator().manual_seed(SEED))]
        self.register_buffer('pixels',perm)
        self.register_buffer('mu',torch.zeros(7))
        self.register_buffer('sd',torch.ones(7))
        layers=[]
        last=9
        for channels in (16,24,32,48):
            layers.extend((nn.Conv2d(last,channels,3,2,1,bias=False),nn.BatchNorm2d(channels),nn.SiLU()))
            last=channels
        self.conv=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.Linear(2*last+7,64),nn.SiLU(),nn.Dropout(.1),nn.Linear(64,1))

    def forward(self,images,geometry):
        # Four objects per question. The same spatial permutation is applied to every channel and view.
        n=len(images)
        x=images.reshape(n,4,3,8,1024).index_select(-1,self.pixels).float()/255
        left=x[:,:1].expand(-1,3,-1,-1,-1)
        right=x[:,1:]
        local=torch.cat((left,right,abs(left-right)),2).transpose(2,3)
        p=local.reshape(-1,9,32,32).contiguous(memory_format=torch.channels_last)
        h=self.conv(p).mean((2,3)).reshape(n,3,8,-1)
        g=((geometry-self.mu)/self.sd).clamp(-4,4)
        features=torch.cat((h.mean(2),h.amax(2),g),-1)
        return self.head(features).squeeze(-1)


def objective(pred,y):
    error=pred-y
    return error.square().mean()+3*(error-error.mean(1,keepdim=True)).square().mean()


def fit(images,triples,geo,labels,shuffle,progress):
    torch.manual_seed(SEED)
    model=LocalRank(shuffle).to(memory_format=torch.channels_last)
    model.mu.copy_(geo.mean((0,1)))
    model.sd.copy_(geo.std((0,1)).clamp_min(.0001))
    assert len(triples)==len(labels)==len(geo)==7985
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.0001)
    generator=torch.Generator().manual_seed(SEED)
    for epoch in range(EPOCHS):
        model.train()
        order=torch.randperm(len(geo),generator=generator)
        total=0.
        for step,q in enumerate(order.split(BATCH),1):
            opt.zero_grad(set_to_none=True)
            scores=model(images[triples[q]],geo[q])
            loss=objective(scores,labels[q])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            total+=loss.item()*len(q)
            if step==1 or step%50==0:progress(epoch+1,step,total/min(len(geo),BATCH*step))
        sched.step()
        assert np.isfinite(total)
    return model.eval()


@torch.inference_mode()
def predict(model,images,triples,geo):
    model.eval()
    indices=torch.arange(len(triples)).split(BATCH)
    scores=torch.cat([model(images[triples[q]],geo[q]) for q in indices]).numpy()
    assert scores.shape==(len(triples),3) and np.isfinite(scores).all()
    return scores


def store(model,path):
    from safetensors.torch import save_file
    temp=path.with_suffix('.tmp')
    save_file({k:t.contiguous() for k,t in model.state_dict().items()},str(temp))
    assert not path.exists()
    temp.replace(path)


def load(path):
    from safetensors.torch import load_file
    m=LocalRank().to(memory_format=torch.channels_last)
    m.load_state_dict(load_file(str(path),device='cpu'),strict=True)
    return m.eval()

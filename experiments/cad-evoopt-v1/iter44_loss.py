"""Change only the weighted classification term to overlap of partial volumes."""
import torch


def partial(logits,target):
    p=logits.sigmoid().flatten(1)
    y=target.flatten(1)
    dice=(2*(p*y).sum(1)+1)/((p.square()+y.square()).sum(1)+1)
    common=torch.minimum(p,y).sum(1)
    union=torch.maximum(p,y).sum(1).clamp_min(1.e-7)
    return ((1-dice)+(1-common/union)).mean()


def check():
    from iter32_net import loss
    # Identical image, known hub, eight mutually exclusive unobservable tabs.
    truth=torch.zeros(8,16,16)
    truth[:,4:8,4:8]=1
    for j in range(8):truth[j,8+j,4:8]=1
    scores=[]
    for prob in torch.linspace(.001,.999,101):
        p=torch.full_like(truth,.00001)
        p[:,4:8,4:8]=.99999
        p[:,8:,4:8]=prob
        logits=torch.logit(p)
        overlap=torch.minimum(p,truth).sum()/torch.maximum(p,truth).sum()
        scores.append([float(prob),float(loss(logits,truth)),float(partial(logits,truth)),float(overlap)])
    a,b=[min(scores,key=lambda row:row[k]) for k in (1,2)]
    assert b[0]<a[0] and b[3]>a[3]
    y=torch.zeros((4,32,32,32))
    y[1]=1
    y[2,12,5:23,8:25]=1
    y[3,8:22,10:22,13]=.25
    raw=torch.zeros_like(y,requires_grad=True)
    err=partial(raw,y)
    err.backward()
    assert torch.isfinite(err) and torch.isfinite(raw.grad).all()
    assert raw.grad[2,12,6,10]<0 and raw.grad[2,12,6,7]>0
    t=y[1:]
    exact=torch.logit(t.clamp(.00001,.99999))
    rounded=exact.clone()
    rounded[t==.25]=6
    assert partial(exact,t)<partial(rounded,t)
    return dict(old_fill=a[0],new_fill=b[0],old_iou=a[3],new_iou=b[3])

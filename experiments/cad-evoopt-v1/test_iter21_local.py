"""Synthetic checks use no evaluation images or labels."""
import tempfile,time
from pathlib import Path
import torch
import iter21_local as m


def check():
    torch.set_num_threads(6)
    torch.manual_seed(42)
    a=m.LocalRank().to(memory_format=torch.channels_last)
    b=m.LocalRank(True).to(memory_format=torch.channels_last)
    assert a.pixels.unique().numel()==1024==b.pixels.unique().numel()
    assert not torch.equal(a.pixels,b.pixels)
    frames=torch.randint(256,(32,4,3,8192),dtype=torch.uint8)
    g=torch.rand(32,3,7)
    u=frames.reshape(32,4,3,8,1024).float()
    v=u.index_select(-1,b.pixels)
    for h in (u,v):
        assert torch.equal(h.sum(-1),u.sum(-1))
        assert torch.equal((h[:,1:]-h[:,:1]).abs().sum(-1),(u[:,1:]-u[:,:1]).abs().sum(-1))
    a.eval()
    with torch.no_grad():
        torch.testing.assert_close(a(frames[:,[0,3,1,2]],g[:,[2,0,1]]),a(frames,g)[:,[2,0,1]])
        torch.testing.assert_close(a(frames,g)[:2],a(frames[:2],g[:2]))
    # Simulated training batch with narrow slots. Same candidates in different order for each query.
    frames=torch.zeros_like(frames)
    grid=frames.reshape(32,4,3,8,32,32)
    grid[:,:,:,:,4:28,4:28]=210
    g.fill_(0.)
    y=torch.zeros(32,3)
    for i in range(32):
        c=i%3
        r=7+i%10
        grid[i,0,:,:,r:r+2,7:18]=0
        for j in range(3):
            shift=(j-c)%3
            grid[i,1+j,:,:,r+shift*3:r+shift*3+2,7:18]=0
            y[i,j]=.91 if not shift else .38
    a.train()
    opt=torch.optim.AdamW(a.parameters(),lr=.002)
    start=time.monotonic()
    for step in range(16):
        opt.zero_grad(set_to_none=True)
        score=a(frames,g)
        loss=m.objective(score,y)
        if step==0:initial=loss.item()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in a.parameters())
        opt.step()
    hits=int((score.argmax(1)==y.argmax(1)).sum())
    assert loss.item()<initial and hits>=28
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'local.safetensors'
        m.store(a,path)
        model=m.load(path)
        torch.testing.assert_close(model(frames,g),a.eval()(frames,g))
        actual=m.predict(model,frames.flatten(0,1),torch.arange(128).reshape(-1,4),g)
        torch.testing.assert_close(torch.from_numpy(actual),model(frames,g))
    print('ok',hits,round(time.monotonic()-start,2),sum(t.numel() for t in a.parameters()))


if __name__=='__main__':check()

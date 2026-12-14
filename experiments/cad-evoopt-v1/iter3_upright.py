"""Screen the other three proper upright orientations using only train RGB descriptors."""
from pathlib import Path
import os
import fcntl
import numpy as np
from bench_manifest import RUN, MAN, read, lines, digest, publish
from iter2_bank import OUT as BANK
from iter2_joint import pin
import iter2_index as ix

OUT=RUN/'iteration2/upright'
D=BANK/'dev'
CAMS=np.array([(1,-1,1),(-1,-1,1),(-1,1,1),(1,1,1),
               (1,1,-1),(1,-1,-1),(-1,-1,-1),(-1,1,-1)])


def permutation(turn):
    rot=np.linalg.matrix_power(np.array([[0,-1,0],[1,0,0],[0,0,1]]),turn)
    ids=[np.where((CAMS==rot@v).all(axis=1))[0].item() for v in CAMS]
    assert sorted(ids)==list(range(8)) and round(np.linalg.det(rot))==1
    return ids


def search(rows):
    assert read(ix.ROOT/'protocol.json')['source']==digest(ix.PARENT)
    assert digest(ix.ROOT/'index.json')==read(BANK/'protocol.json')['bank']
    turns=range(4)
    excluded=set()
    xs=[]
    for t in turns:
        for r in rows:
            x,h=ix.query(dict(images=[r['images'][j] for j in permutation(t)]))
            xs.append(x)
            excluded.add(h)
    x=np.asarray(xs,np.float32)
    xnorm=(x*x).sum(-1)
    winners=[[] for r in xs]
    n=0
    exact=0
    for s in read(ix.ROOT/'index.json'):
        file=ix.path(s['shard'])
        assert digest(file)==s['sha']
        with np.load(file,allow_pickle=False) as z:
            y=z['desc'].astype(np.float32)
            ids=z['ids'];keys=z['keys']
        total=np.zeros((len(xs),len(y)),dtype=np.float32)
        for k,w in enumerate((.55,.30,.15)):
            b=y[:,k]
            dot=x[:,k]@b.T
            total+=w*dot/(xnorm[:,k,None]+(b*b).sum(1)[None,:]-dot+1e-6)
        skip=np.isin(keys,list(excluded))
        exact+=int(skip.sum())
        total[:,skip]=-1.
        idx=np.argpartition(-total,8,axis=1)[:,:8]
        for i,row in enumerate(idx):
            winners[i].extend((float(total[i,j]),str(ids[j]),str(keys[j])) for j in row if total[i,j]>=0)
            winners[i]=sorted(winners[i],key=lambda v:(-v[0],v[1]))[:8]
        n+=len(y)
        publish(OUT/'progress.json',dict(n=n,pid=os.getpid()))
    result={}
    for i,q in enumerate(rows):
        options=[]
        seen=set()
        for t in turns:
            for v,sid,key in winners[i+t*len(rows)]:
                if (key,t) in seen:continue
                seen.add((key,t))
                options.append(dict(id=sid,key=key,sim=v,turn=t))
        choices=sorted(options,key=lambda a:(-a['sim'],a['turn'],a['id']))
        result[q['id']]=choices
    return result,exact,n


def main():
    inputs=lines(MAN/'image_dev.jsonl')
    assert len(inputs)==len({r['id'] for r in inputs})==60
    pin(OUT/'protocol.json',dict(images=digest(MAN/'image_dev.jsonl'),bank=digest(ix.ROOT/'index.json'),
        source=digest(Path(__file__)),test='at least 10/60 with best coarse match improved by .02 before running execution'))
    ranked,count,n=search(inputs)
    pin(OUT/'image_rank.json',ranked)
    prior=read(D/'shortlist.json')
    old=[];new=[];winners=[]
    for sid,items in ranked.items():
        a=next(x for x in items if x['turn']==0)
        assert abs(a['sim']-prior[sid]['options'][0]['sim'])<1e-5
        old.append(a['sim']);new.append(items[0]['sim']);winners.append(items[0]['turn'])
    d=np.array(new)-np.array(old)
    publish(OUT/'report.json',dict(n=len(d),pool=n,excluded=count,old=float(np.mean(old)),new=float(np.mean(new)),
        best_rotations=[winners.count(i) for i in range(4)],gain_ge_02=int(sum(d>=.02)),gain_ge_05=int(sum(d>=.05)),
        advance=bool(sum(d>=.02)>=10),seal=digest(OUT/'image_rank.json')))


if __name__=='__main__':
    os.umask(0o077)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()

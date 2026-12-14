"""Re-encode the previously locked train/check set, keeping precise 128px input evidence."""
from pathlib import Path
import os,fcntl,time,hashlib
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
import cv2
from bench_manifest import read,digest,lines,RUN,SIM,publish
from iter2_joint import pin
from no_retrieval_data64 import ROOT,CACHE

OUT=RUN/'no_retrieval/detail128_v1'
STORE=CACHE.parent/'detail128_v1'
X=STORE/'views.npy'
cv2.setNumThreads(1)


def encode(paths,verify=None):
    assert len(paths)==8
    hi=np.empty((3,8,128,128),np.uint8)
    for j,name in enumerate(paths):
        p=Path(name).resolve()
        if verify is not None:assert p.is_relative_to('/data/lzh/cache/sim_sft_v1/pool_assets')
        else:assert p.is_relative_to('/data/lzh') and 'holdout' not in p.parts
        rgb=cv2.imread(str(p))
        assert rgb.shape==(256,256,3)
        gray=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)
        planes=(cv2.inRange(rgb,(0,0,0),(232,232,232)),255-gray,cv2.Canny(gray,40,100))
        for k,plane in enumerate(planes):
            if verify is not None:
                assert np.array_equal(verify[k,j],cv2.resize(plane,(64,64),interpolation=cv2.INTER_AREA))
            hi[k,j]=cv2.resize(plane,(128,128),interpolation=cv2.INTER_AREA)
    return hi


def run():
    d=read(ROOT/'dataset.json')
    plan=read(ROOT/'dataset_protocol.json')
    assert digest(ROOT/'dataset_protocol.json')==d['protocol']
    assert digest(ROOT/'indices.json')==d['indices'] and digest(CACHE/'images.npy')==d['hashes']['images']
    split=RUN/'iteration2/learned_material_v2/split.json'
    index=SIM/'retrieval/pool20k.jsonl'
    assert digest(split)==plan['source'] and digest(index)==plan['index']
    assert digest(SIM/'split_audit.json')==plan['audit'] and not any(read(SIM/'split_audit.json')['intersections'].values())
    previous=read(split)
    ids=previous['train']+previous['check']
    chosen=read(ROOT/'indices.json')
    train,check=chosen['train'],chosen['check']
    assert len(train)==9223 and len(check)==382 and max(train)<9256<=min(check)
    pool=lines(index)
    pin(OUT/'image_protocol.json',dict(script=digest(Path(__file__)),prior=digest(ROOT/'dataset.json'),
         train=len(train),check=len(check),method='Ordered mask, inverted grayscale and edge map at 128. Compare all 64 channels to locked dataset. No other split loaded.'))
    lo=np.load(CACHE/'images.npy',mmap_mode='r',allow_pickle=False)
    assert len(ids)==len(lo)==9640
    tmp=X.with_suffix('.pending')
    assert not tmp.exists() and not X.exists()
    hi=np.lib.format.open_memmap(tmp,mode='w+',dtype='uint8',shape=(len(ids),3,8,128,128))
    start=time.time()
    def one(j):
        hi[j]=encode(pool[ids[j]]['images'],lo[j])
        return j,hashlib.sha256(hi[j]).hexdigest()
    hashes={}
    with ThreadPoolExecutor(8) as ex:
        for f in as_completed([ex.submit(one,j) for j in train+check]):
            j,s=f.result()
            hashes[j]=s
            if len(hashes)%500==0:publish(OUT/'prepare.json',dict(pid=os.getpid(),n=len(hashes),elapsed=time.time()-start))
    cross={hashes[j] for j in train}&{hashes[j] for j in check}
    assert not cross and len(hashes)==9605
    hi.flush()
    del hi
    tmp.replace(X)
    pin(OUT/'images.json',dict(n=len(hashes),verified_views=8*len(hashes),train_check_encoded_duplicates=len(cross),
         protocol=digest(OUT/'image_protocol.json'),views=digest(X),elapsed=time.time()-start))


if __name__=='__main__':
    assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
    os.umask(0o077)
    STORE.mkdir(exist_ok=True,parents=True)
    with (OUT/'prepare.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'images.json').exists():run()

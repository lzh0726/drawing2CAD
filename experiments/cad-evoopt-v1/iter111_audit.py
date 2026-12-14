"""Revalidate all caches, each selected programme and all score pairs after completion."""
import hashlib
import json
import iter109_audit as rigid
from iter24_audit import OLD, NORM, ROOT, read, digest

NEW = ROOT/'final500_pose_resume'
PREV = ROOT/'final500_pose_rigid'
PROTOCOL = 'eff535ce1b46708f738f92f049c2ae77f3d37030ac4ecd4a1c06ac2c888e24b0'


def replay(folder,tag,n):
    rec = read(NEW/'protocol.json',PROTOCOL)['recovery']
    assert digest(folder/'protocol.json')==rec[tag+'_protocol']
    caches=sorted((folder/'blind').glob('*.json'))
    assert len(caches)==rec[tag+'_n']==n
    hashes=[]
    for f in caches:
        h=digest(f)
        before=read(f,h)
        hashes.append(h)
        assert before['bind']['inputs'][0]==rec[tag+'_protocol']
        before['bind']['inputs'][0]=PROTOCOL
        assert before==read(NEW/'blind'/f.name)
    assert hashlib.sha256(''.join(hashes).encode()).hexdigest()==rec[tag+'_cache']
    return len(caches)


def audit():
    if not __debug__:
        raise RuntimeError('Checks required')
    assert digest(NEW/'protocol.json')==PROTOCOL
    previous=rigid.NEW
    try:
        rigid.NEW=NEW
        proof=rigid.audit()
    finally:
        rigid.NEW=previous
    return dict(proof,first_cache=132,second_cache=replay(PREV,'replay',188),third_cache=replay(ROOT/'final500_pose_exact','exact',266))


if __name__=='__main__':
    print(json.dumps(audit(),allow_nan=False))

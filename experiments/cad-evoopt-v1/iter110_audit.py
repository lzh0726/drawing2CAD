"""Revalidate both caches, each selected programme and all score pairs after completion."""
import hashlib
import json
import iter109_audit as rigid
from iter24_audit import OLD, NORM, ROOT, read, digest

NEW = ROOT/'final500_pose_exact'
PREV = ROOT/'final500_pose_rigid'
PROTOCOL = 'b73435ea5e346ef0c3dfa37f12ffa478bab5aa2ff1643dca451e90a66f2b51d1'


def replay():
    rec = read(NEW/'protocol.json',PROTOCOL)['recovery']
    assert digest(PREV/'protocol.json')==rec['replay_protocol']
    caches=sorted((PREV/'blind').glob('*.json'))
    assert len(caches)==rec['replay_n']==188
    hashes=[]
    for f in caches:
        h=digest(f)
        before=read(f,h)
        hashes.append(h)
        assert before['bind']['inputs'][0]==rec['replay_protocol']
        before['bind']['inputs'][0]=PROTOCOL
        assert before==read(NEW/'blind'/f.name)
    assert hashlib.sha256(''.join(hashes).encode()).hexdigest()==rec['replay_cache']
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
    return dict(proof,first_cache=132,second_cache=replay())


if __name__=='__main__':
    print(json.dumps(audit(),allow_nan=False))

"""Recheck the locked 500 and the extra rigid-body measurements without executing CAD."""
import hashlib
import json
import numpy as np

import iter24_audit as original
from iter24_audit import ROOT, data, digest, read

PARENT = ROOT/'final500_pose_agreement'
NEW = ROOT/'final500_pose_rigid'
PARENT_SHA = '7034ea03548bad12f7e96d1166c6f57a91a1eab5c9d1e6633210f217b0b06dc4'
CACHE_SHA = '40bca3c3c3a0b93077736f7b19e94d593b50f7c50e62561ea1679beafe90f4f6'


def rotation(k):
    # Signed axis permutations for the six tilts, followed by Z quarter turns.
    assert type(k) is int and 0 <= k < 24
    axes = ((1,2,3),(-1,2,-3),(1,-3,2),(1,3,-2),(3,2,-1),(-3,2,1))[k//4]
    x,y,z = [np.sign(a)*np.eye(3,dtype=int)[abs(a)-1] for a in axes]
    for _ in range(k%4):
        x,y = -y,x
    return np.array([x,y,z])


def vec(values, n=3):
    v = np.asarray(values,dtype=float)
    assert v.shape == (n,) and np.isfinite(v).all()
    return v


def check_rigid(b, code):
    assert b['method'] == 'pose'
    item, r = b['extra'][b['after']], b['rigid']
    assert item['ok'] and item['source'] == r['source'] and item['turn'] == r['turn']
    assert r['sha'] == b['sha'] == hashlib.sha256(code.encode()).hexdigest()
    mat, delta = rotation(r['turn']), vec(r['delta'])
    assert np.array_equal(mat,r['matrix'])
    q0,q1 = r['pair']
    for q in (q0,q1):
        assert q['valid_single'] is True and (vec(q['dimensions'])>0).all()
        assert len(q['topo']) == 3 and all(type(t) is int and t >= 0 for t in q['topo'])
        assert q['topo'][2] > 0
    assert q0['topo'] == q1['topo']
    for field in ('area','volume'):
        a,b1 = q0[field],q1[field]
        assert 0 < a < np.inf and 0 < b1 < np.inf and np.isclose(a,b1,rtol=1.e-6)
    dims, center = vec(q0['dimensions']), vec(q0['center'])
    extent = abs(mat)@dims
    fraction = center/dims
    anchor = np.rint(2*fraction)*.5
    anchored = (abs(anchor)<=.5)&(abs(anchor-fraction)<1.e-5)
    shift = np.where(anchored,extent*anchor,center) - mat@center
    assert np.array_equal(delta,shift)
    if np.linalg.norm(shift) >= 1.e-6*dims.max():
        tail = '\nresult = result.translate('+repr(tuple(delta.tolist()))+')'
        assert code.endswith(tail) and hashlib.sha256(code[:-len(tail)].encode()).hexdigest() == item['sha']
    else:
        assert item['sha'] == b['sha']
    tol = 1.e-5*dims.max()
    assert not (np.allclose(vec(q1['dimensions']),extent,rtol=1.e-5,atol=1.e-5)
                and np.allclose(vec(q1['center']),mat@center+shift,atol=tol))
    src,dst = [vec(q['support'],6).reshape(2,3) for q in (q0,q1)]
    size = src[1]-src[0]
    assert (size>0).all() and (dst[1]>dst[0]).all()
    assert np.allclose(dst[1]-dst[0],abs(mat)@size,rtol=1.e-5,atol=1.e-5)
    tol = 1.e-5*size.max()
    assert np.allclose(dst.mean(0),mat@src.mean(0)+delta,atol=tol)
    assert np.allclose(vec(q1['com']),mat@vec(q0['com'])+delta,atol=tol)


def recovery(proof):
    parent = read(PARENT/'protocol.json',PARENT_SHA)
    plan = read(NEW/'protocol.json',proof['protocol'])
    rec = plan['recovery']
    assert (rec['parent'],rec['cache'],rec['n']) == (PARENT_SHA,CACHE_SHA,132)
    assert all(plan[k] == v for k,v in parent.items() if k != 'scripts')
    assert parent['scripts'].items() <= plan['scripts'].items()
    for name in ('rotated/shortlist.json','rotated/admitted.json','geometry/orders.json','geometry/supplements.json'):
        assert digest(PARENT/name) == digest(NEW/name)
    lock = read(NEW/'prediction_lock.json')
    rows = read(NEW/'C/sealed.json',lock['sealed_sha256'])['rows']
    ids = [json.loads(line)['id'] for line in data(ROOT.parent/'final500_abc/images.jsonl').splitlines() if line.strip()]
    assert ids == [t['id'] for t in rows] and len(ids) == 500
    prior = {p.stem for p in (PARENT/'blind').glob('*.json')}
    assert len(prior)==132 and prior <= set(ids)
    hashes, count = [],0
    for t in rows:
        name = t['id']+'.json'
        receipt = read(NEW/'blind'/name,t['blind_sha256'])
        if t['id'] in prior:
            path = PARENT/'blind'/name
            hashes.append(digest(path))
            old = read(path,hashes[-1])
            assert old['bind']['inputs'][0] == PARENT_SHA
            old['bind']['inputs'][0] = proof['protocol']
            assert old == receipt
        if 'rigid' in receipt:
            check_rigid(receipt,t['code'])
            count += 1
    assert hashlib.sha256(''.join(hashes).encode()).hexdigest() == CACHE_SHA
    return count


def audit():
    if not __debug__:
        raise RuntimeError('Assertions required')
    previous = original.NEW
    try:
        original.NEW = NEW
        proof = original.audit()
    finally:
        original.NEW = previous
    return dict(proof,rigid=recovery(proof))


if __name__ == '__main__':
    print(json.dumps(audit(),allow_nan=False))

from bench_manifest import RUN, SIM, MAN, read, lines, digest, publish
from pathlib import Path
"""Replay visual choices on locked Dev-Evolve revisions without reference labels."""
import json
import os
from bench_manifest import write
from evo_search import accept_b, rank_key

arm = RUN/'bench/base'
out = RUN/'diagnostics/dev_B'


def gates(a, b, floor):
    if not b['valid_single']:
        return ['invalid']
    flags = []
    if b['judge_score'] <= a['judge_score'] + .003: flags.append('J')
    if b['sil'] < max(floor, a['sil'] - .02): flags.append('sil')
    if min(v['score']-u['score'] for u,v in zip(a['views'], b['views'])) <= -.05: flags.append('view')
    assert (not flags) == accept_b(a,b,floor)
    return flags


def replay(spec):
    sid = spec['id']
    for name, sha in spec['files'].items():
        stage,key = name.split('/')
        assert digest(arm/stage/sid/(key+'.json')) == sha
    a = read(arm/'A'/sid/'winning.json')
    floor = a['sil_floor']
    root = a['winner']
    assert root['valid_single'] and root['code'] == a['branches'][0]['code']
    pool = {'A':root, **{f's{i}':b for i,b in enumerate(a['branches'])}}
    log = {}
    for event in spec['events']:
        k = event['key']
        c = pool[k] = read(arm/'B'/sid/(k+'.json'))['candidate']
        local = gates(pool[event['parent']], c, floor)
        assert (not local) == event['accepted']
        log[k] = dict(local=local, global_gate=gates(root,c,floor), tokens=sum(x['completion_tokens'] for x in c['events']))
    def pick(keys):
        return min(['A']+list(keys),key=lambda k:rank_key(pool[k]))
    def prefix(n,r):
        chosen = []
        used = 0
        for i in range(min(n,len(a['branches']))):
            cur = f's{i}'
            for t in range(1,r+1):
                k=f'b{i}_{t}'
                if not log[k]['local']: cur=k
                used+=log[k]['tokens']
            if accept_b(root,pool[cur],floor): chosen.append(cur)
        return dict(key=pick(chosen),tokens=used)
    variants = {f'b{n}r{r}':prefix(n,r) for n in (1,2) for r in (1,2)}
    assert variants['b2r2']['key'] == spec['chosen']
    def alternative(ok):
        return dict(key=pick(k for k,e in log.items() if ok(k,e)),tokens=variants['b2r2']['tokens'])
    variants['all_global'] = alternative(lambda k,e:not e['global_gate'])
    variants['rank_only'] = alternative(lambda k,e:pool[k]['valid_single'])
    return dict(id=sid,variants=variants,log=log)


if __name__=='__main__':
    os.umask(0o077)
    seal = out/'sealed.json'
    meta = read(seal)
    assert digest(arm/'blind_protocol.json') == meta['protocol']
    assert digest(Path('evo_search.py')) == read(arm/'blind_protocol.json')['search']
    ids = [x['id'] for x in lines(MAN/'image_dev.jsonl')]
    assert len(set(ids))==len(ids)==60 and ids==[x['id'] for x in meta['cases']]
    rows = [replay(s) for s in meta['cases']]
    data = dict(split='dev',seal_sha256=digest(seal),script=digest(Path(__file__)),rows=rows)
    write(out/'alternatives.json',json.dumps(data,sort_keys=True).encode(),immutable=True)
    print('dev',len(rows),sum(len(x['log']) for x in rows),digest(out/'alternatives.json'))


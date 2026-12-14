"""Continue iter24 in a separate directory. Supplement uncertain bounds before sealing."""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    sys.dont_write_bytecode=True
    import iter24_gate as gate
    confirmation=gate.approval()
    if not __debug__ or not isinstance(confirmation,str) or len(confirmation)!=64:
        raise RuntimeError('Missing confirmation digest')

    import fcntl
    from bench_manifest import digest,lines,publish,read
    assert digest(gate.ROOT/'score/report.json')==confirmation
    import iter24_score as scorer
    import iter109_rigid as rigid
    import hashlib
    from bench_manifest import write
    from iter24_score import O,F,BANK,BANK_SHA,index
    from iter2_joint import pin,sha
    from iter2_library import training_code,ix
    import iter20_select as route
    parent=O
    O=scorer.O=parent.parent/'final500_pose_exact'
    resume=O.parent/'final500_pose_rigid'
    recovery=dict(replay_protocol='5b70bc5a1224ddb4b2e3b7f8160f8c8d10f3ecf416f9fd4624a7f8fb032493de',
        replay_cache='e7e69995d240fd751a2f2519446976c174f2d3a83c9cf9bf6ff829aaa19e0ec9',
        replay_n=188,replay_rule='Preserve both prior blind caches. Only recover float suffixes matching the exact prior SHA, then recheck geometry.',
        parent='7034ea03548bad12f7e96d1166c6f57a91a1eab5c9d1e6633210f217b0b06dc4',
        cache='40bca3c3c3a0b93077736f7b19e94d593b50f7c50e62561ea1679beafe90f4f6',n=132,
        rule='No changes to rank, transform or scoring. For differing BBoxes recheck six supporting planes, topology, area, volume and center of mass in isolation.',
        assets={'rotated/shortlist.json':'ac829c9180497b3c0233166a85d728818b6ee976157d3048ee555f60f652d746',
            'rotated/admitted.json':'7b353dfcda780693145e37422992415c99e8d42e9db999341da08539ceb45402',
            'geometry/orders.json':'44223c94ebff5e9b3e0c9a3cf68580b9fcd5ff1089293e2ea6a53db82355f919',
            'geometry/supplements.json':'44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a'})
    geo=route.geo
    rotated,geometry=O/'rotated',O/'geometry'

    def state(phase,**extra):
        publish(O/'state.json',dict(phase=phase,at=time.time(),pid=os.getpid(),**extra,
            start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))

    def sources():
        assert digest(BANK/'summary.json')==BANK_SHA
        prior=read(BANK/'summary.json')
        lock=read(BANK/'prediction_lock.json')
        bp=read(BANK/'protocol.json')
        fp=read(F/'protocol.json')
        lib=read(BANK/'library_lock.json')
        assert lock['sealed_sha256']==prior['sealed_sha256']==digest(BANK/'C/sealed.json')
        assert lock['protocol_sha256']==prior['protocol_sha256']==lib['protocol']==digest(BANK/'protocol.json')
        assert lock['views']==bp['views']==digest(BANK/'view_lock.json')
        assert lock['library']==digest(BANK/'library_lock.json')
        assert lib['admitted']==digest(BANK/'admitted.json') and lib['shortlist']==digest(BANK/'shortlist.json')
        assert bp['source_protocol_sha256']==digest(F/'protocol.json') and fp['images_sha256']==digest(F/'images.jsonl')
        assert bp['start_sha256']==digest(F/'B/sealed.json') and bp['old_seal_sha256']==digest(F/'C/sealed.json')
        assert bp['refs_sha256']==fp['refs_sha256'] and bp['n']==500 and bp['metric']==scorer.NORM
        assert bp['model']==fp['model']=='qwen4-35b' and bp['topology']=='A_mtp' and bp['lora'] is False
        assert all(digest(Path(k))==v for k,v in bp['scripts'].items())
        rows=lines(F/'images.jsonl')
        ids=index(rows).keys()
        peers=read(BANK/'admitted.json')['neighbors']
        views=read(BANK/'view_lock.json')
        assert ids==peers.keys()==views.keys()==lib['rgb'].keys()
        assert ids.isdisjoint(q['id'] for q in lines(ix.PARENT))
        for r in rows:
            i=r['id']
            assert set(r)=={'id','images'} and len(r['images'])==8
            assert all(Path(p).resolve()==F/'views'/f'{i}_{j}.png' for j,p in enumerate(r['images']))
            assert views[i]==[digest(Path(p)) for p in r['images']] and lib['rgb'][i]==ix.query(r)[1]
        assert not set(lib['rgb'].values()).intersection(q['key'] for g in peers.values() for q in g)
        pin(O/'view_lock.json',views)
        assert digest(parent/'protocol.json')==recovery['parent']
        assert not (parent/'prediction_lock.json').exists() and not (parent/'scores').exists()
        assert digest(parent/'view_lock.json')==digest(O/'view_lock.json')==bp['views']
        p=read(parent/'protocol.json')
        assert p['confirmation']==confirmation and p['incumbent_lock']==digest(BANK/'prediction_lock.json')
        assert p['rule']==read(gate.ROOT/'protocol.json')['rule'] and p['incumbent_summary']==BANK_SHA
        assert all(digest(Path(k))==v for k,v in p['scripts'].items())
        existing=[parent/'blind'/(r['id']+'.json') for r in rows]
        hashes=[digest(t) for t in existing if t.is_file()]
        assert len(hashes)==recovery['n']==len(list((parent/'blind').glob('*.json')))
        assert hashlib.sha256(''.join(hashes).encode()).hexdigest()==recovery['cache']
        assert digest(resume/'protocol.json')==recovery['replay_protocol']
        assert not (resume/'prediction_lock.json').exists() and not (resume/'scores').exists()
        replay=[digest(z) for z in sorted((resume/'blind').glob('*.json'))]
        assert len(replay)==recovery['replay_n']
        assert hashlib.sha256(''.join(replay).encode()).hexdigest()==recovery['replay_cache']
        for k in ('iter110_release.py','iter109_release.py','iter109_rigid.py','iter24_audit.py','iter109_audit.py'):
            p['scripts'][k]=digest(Path(k))
        pin(O/'protocol.json',dict(p,recovery=recovery))
        return rows,peers,lib

    def prepare(peers):
        for key,h in recovery['assets'].items():
            assert (parent/key).resolve()==parent/key and digest(parent/key)==h
            write(O/key,(parent/key).read_bytes(),immutable=True)
            assert digest(O/key)==h
        assert read(geometry/'supplements.json')=={}
        entry=read(rotated/'admitted.json')
        turns=entry['neighbors']
        orders=read(geometry/'orders.json')
        assert turns.keys()==peers.keys()==orders.keys() and not entry['verdicts'].get('probe_error')
        pool={q['id'] for q in lines(ix.PARENT)}
        for table in (peers,turns):
            assert all(len(g)==3 and all(q['id'] in pool for q in g) for g in table.values())
        assert all(0<=q['turn']<24 for g in turns.values() for q in g)
        return turns,orders

    def exact_motion(bridge,entry,code,expected):
        # Recover a previous translation string despite rounding noise. Only its original digest is allowed.
        from itertools import product
        import ast
        import numpy as np
        head,marker,tail=code.rpartition('\nresult = result.translate(')
        k=entry['turn']
        src=training_code(entry)
        assert marker and head==(route.transform(src,k) if k else src)
        delta=np.asarray(ast.literal_eval(tail[:-1]))
        d,c,v=route.frame(bridge,src)
        assert np.allclose(delta,route.offset(k,d,c)[0],rtol=0,atol=1e-12*d.max())
        def close(a,unit):
            return np.unique([a+j*unit for j in range(-10,11)]+[a+j*np.spacing(a) for j in range(-8,9)])
        for xyz in product(*(close(a,u) for a,u in zip(delta,np.spacing(d)/2))):
            shift=np.array(xyz)
            restored=head+marker+repr(tuple(shift.tolist()))+')'
            if sha(restored)!=expected:continue
            assert np.max(np.abs(shift-delta))<1.e-12*d.max()
            length,bbox,vol=route.frame(bridge,restored)
            r=route.rotation(k)
            assert np.allclose(length,abs(r)@d,rtol=1.e-5,atol=1.e-5)
            assert np.allclose(bbox,r@c+shift,atol=1.e-5*d.max()) and np.isclose(v,vol,rtol=1.e-6)
            return restored
        raise ValueError('Unable to reproduce pinned bytes')

    def predict():
        rows,peers,lib=sources()
        old=index(read(BANK/'C/sealed.json')['rows'])
        b,c=[index(read(F/k/'sealed.json')['rows']) for k in 'BC']
        assert old.keys()==b.keys()==c.keys()==peers.keys()
        bridge=route.cp.sandbox()
        probe=rigid.measure_bridge(O/'support_sandbox')
        turns,orders=prepare(peers)
        assets=[O/'protocol.json',rotated/'shortlist.json',rotated/'admitted.json',geometry/'orders.json',
                geometry/'supplements.json',BANK/'library_lock.json']
        binding=[digest(f) for f in assets]

        def one(r):
            i=r['id']
            src=BANK/'blind'/(i+'.json')
            assert digest(src)==old[i]['blind_sha256']
            saved=read(src)
            assert saved['id']==i and saved['bind']==dict(views=lib['rgb'][i],plan=binding[-1],
                initial=digest(F/'B'/i/'winning.json'),original=sha(c[i]['code'] or ''))
            keys=['base']+(['joint'] if b[i]['valid_single'] else [])+list(geo.KEYS)
            codes=saved['variants']
            assert codes.keys()==saved['scores'].keys()==set(keys) and codes['base']==(c[i]['code'] or '')
            scores={k:saved['scores'][k] for k in keys}
            assert all(sha(codes[k])==scores[k]['sha'] for k in keys)
            assert all(codes[k]==training_code(t) for k,t in zip(geo.KEYS,peers[i]))
            before=route.incumbent(scores)
            assert before==saved['chosen']==old[i]['arm'] and codes[before]==old[i]['code']
            assert scores[before]['ok']==old[i]['valid_single']
            path=O/'blind'/(i+'.json')
            bind=dict(inputs=binding,prior=old[i]['blind_sha256'])
            existing=parent/'blind'/path.name
            prev=read(existing) if existing.is_file() else None
            checkpoint=resume/'blind'/path.name
            rep=read(checkpoint) if checkpoint.exists() else None
            cached=prev or rep or (read(path) if path.exists() else None)
            assert all(k in orders[i]['valid'] for k in geo.KEYS if scores[k]['ok'])
            additions={}
            for j,t in enumerate(turns[i]):
                k=t['turn']
                code=training_code(t)
                if not k and code in codes.values():continue
                name='extra'+str(j)
                candidate=route.transform(code,k) if k else code
                v=cached['extra'][name] if cached else dict(route.visual(bridge,r,candidate),source=sha(code),turn=k)
                assert v['turn']==k and v['source']==sha(code) and v['sha']==sha(candidate)
                additions[name]=v
            start,after,method=route.select(scores,additions,orders[i])
            assert start==before
            if method=='pose':
                code,note=rigid.datum(route,bridge,probe,turns[i][int(after[5:])],additions[after])
                if cached and sha(code)!=cached['sha']:
                    code=exact_motion(bridge,turns[i][int(after[5:])],code,cached['sha'])
            else:
                code,note=codes[after],{}
            receipt=dict(id=i,bind=bind,extra=additions,before=before,after=after,method=method,sha=sha(code),**note)
            if prev:
                assert prev==dict(receipt,bind=dict(bind,inputs=[recovery['parent']]+binding[1:]))
            if rep:
                assert rep==dict(receipt,bind=dict(bind,inputs=[recovery['replay_protocol']]+binding[1:]))
            pin(path,receipt)
            return dict(old[i],arm=after,code=code,method=method,blind_sha256=digest(path),
                        truncated=old[i]['truncated'] if after==before else False,
                        valid_single=method=='pose' or scores[after]['ok'])

        state('blind',n=0)
        result=[]
        with ThreadPoolExecutor(max_workers=12) as pool:
            for item in pool.map(one,rows):
                result.append(item)
                if len(result)%10==0:state('blind',n=len(result))
        assert index(result).keys()==old.keys() and gate.approval()==confirmation
        sources()
        assert all(q['blind_sha256']==digest(O/'blind'/(q['id']+'.json')) for q in result)
        assert binding==[digest(f) for f in assets]
        pin(O/'C/sealed.json',dict(stage='C',model='qwen4-35b',rows=result))
        pin(O/'prediction_lock.json',dict(protocol_sha256=binding[0],sealed_sha256=digest(O/'C/sealed.json'),
            views=digest(O/'view_lock.json'),assets=binding))

    os.umask(0o077)
    assert O.resolve()==O and BANK.resolve()==BANK and F.resolve()==F and O not in (BANK,F)
    assert all(p.resolve()==p for p in (rotated,geometry,O/'blind',O/'scores',O/'C',O/'lock'))
    O.mkdir(parents=True,exist_ok=True)
    with (O/'lock').open('a') as lock, (parent/'lock').open('r') as oldlock, (resume/'lock').open('r') as rlock:
        fcntl.flock(rlock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(oldlock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            state('verify')
            if not (O/'prediction_lock.json').exists():predict()
            scorer.release()
            state('score')
            report=read(O/'summary.json') if (O/'summary.json').exists() else scorer.score()
            assert report['status']=='completed' and report['n']==500 and report['confirmation']==confirmation
            state('completed',summary=digest(O/'summary.json'),target=report['reached_0p70'])
        except Exception as e:
            state('attention_required',reason=type(e).__name__)
            raise


if __name__=='__main__':
    main()

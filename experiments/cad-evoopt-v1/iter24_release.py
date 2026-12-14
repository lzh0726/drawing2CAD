"""One manual test500 release. Reuse bank80's blind predictions, never its labels."""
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
    import iter86_replay as replay
    from iter24_score import O,F,BANK,BANK_SHA,index
    from iter2_joint import pin,sha
    from iter2_library import admit,training_code,ix
    import iter20_select as route
    import iter13_val as pose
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
        names=['iter24_release.py','iter24_gate.py','iter24_score.py','iter20_select.py','iter20_geometry.py',
               'iter86_replay.py','iter20_measurement_check.py','center_probe.py',
               'iter13_val.py','iter11_datum.py','iter11_pose.py','iter11_occt.py','iter2_library.py','iter2_index.py']
        plan={k:bp[k] for k in ('n','model','lora','metric','topology','views','refs_sha256',
            'source_protocol_sha256','old_seal_sha256','start_sha256','policy','threshold')}
        pin(O/'protocol.json',dict(plan,confirmation=confirmation,incumbent_summary=BANK_SHA,
            incumbent_lock=digest(BANK/'prediction_lock.json'),rule=read(gate.ROOT/'protocol.json')['rule'],
            scripts={**bp['scripts'],**{k:digest(Path(k)) for k in names}},references_after_seal=True))
        return rows,peers,lib

    def prepare(rows,peers,old,bridge):
        # The reused helpers write progress and measurement caches via module globals.
        saved=pose.OUT,pose.state,geo.OUT,geo.state,geo.fill.OUT
        try:
            pose.OUT,pose.state,geo.OUT,geo.state,geo.fill.OUT=rotated,state,geometry,state,geometry/'measure'
            if not (rotated/'scan.json').exists():
                options,count=pose.retrieve(rows,'rotation_search')
                pin(rotated/'shortlist.json',options)
                pin(rotated/'scan.json',dict(excluded=count,sha=digest(rotated/'shortlist.json')))
            assert read(rotated/'scan.json')['sha']==digest(rotated/'shortlist.json')
            state('admit')
            if not (rotated/'admitted.json').exists():admit(rows,rotated)
            entry=read(rotated/'admitted.json')
            turns=entry['neighbors']
            train=lines(ix.PARENT)
            pool={q['id'] for q in train}
            assert turns.keys()==peers.keys() and not entry['verdicts'].get('probe_error')
            for table in (peers,turns):
                assert all(len(g)==3 and all(q['id'] in pool for q in g) for g in table.values())
            assert all(0<=q['turn']<24 for g in turns.values() for q in g)
            orders,_=geo.measure(peers)
            # Use the same fixed five-render check as the validation supplement.
            # An unresolved measurement still blocks selection.
            images=index(rows)
            supplements={}
            for i,row in old.items():
                src=BANK/'blind'/(i+'.json')
                assert digest(src)==row['blind_sha256']
                scores=read(src)['scores']
                for k,peer in zip(geo.KEYS,peers[i],strict=True):
                    if scores[k]['ok'] and k not in orders[i]['valid']:
                        ident,receipt=replay.complete(geometry,images[i],k,training_code(peer),
                            scores[k],orders[i],bridge,geo.CUT)
                        supplements[ident]=receipt
                assert all(k in orders[i]['valid'] for k in geo.KEYS if scores[k]['ok'])
            pin(geometry/'supplements.json',supplements)
            geo.rank_high(rows,train,peers,orders)
            pin(geometry/'orders.json',orders)
            return turns,orders
        finally:
            pose.OUT,pose.state,geo.OUT,geo.state,geo.fill.OUT=saved

    def predict():
        rows,peers,lib=sources()
        old=index(read(BANK/'C/sealed.json')['rows'])
        b,c=[index(read(F/k/'sealed.json')['rows']) for k in 'BC']
        assert old.keys()==b.keys()==c.keys()==peers.keys()
        bridge=route.cp.sandbox()
        turns,orders=prepare(rows,peers,old,bridge)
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
            cached=read(path) if path.exists() else None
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
            code=(route.datum(bridge,turns[i][int(after[5:])],additions[after]) if method=='pose' else codes[after])
            pin(path,dict(id=i,bind=bind,extra=additions,before=before,after=after,method=method,sha=sha(code)))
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
    with (O/'lock').open('a') as lock:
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

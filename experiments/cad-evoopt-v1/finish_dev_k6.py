"""Join the sealed shadow selectors to one complete, independently scored 60-case replay."""
import os
import sys
import subprocess
from pathlib import Path
from bench_manifest import MAN, RUN, read, lines, digest, publish
from dev_k6_summary import summarize


def main():
    os.umask(0o077)
    root=RUN/'diagnostics'
    k6=root/'dev_k6'
    source=k6/'report_60.json'
    r=read(source)
    result=summarize(r)
    ids={v['id'] for v in lines(MAN/'image_dev.jsonl')}
    assert len(ids)==60 and ids=={v['id'] for v in r['cases']}
    refs={x['id']:x['step_sha256'] for x in lines(MAN/'bench_refs.jsonl') if x['split']=='dev'}
    assert digest(MAN/'bench_refs.jsonl')==read(RUN/'manifest_audit.json')['reference_manifest']
    policy=read(RUN/'stage0_judge_release.json')
    n_scored=0
    for item in r['cases']:
        sid=item['id']
        seal=read(k6/'sealed'/(sid+'.json'))
        assert seal['choice']==item['choice'] and len(seal['hashes'])==6
        sil={}
        for i,sha in enumerate(seal['hashes']):
            path=RUN/'bench/base/A'/sid/f'a{i}.json'
            assert digest(path)==sha
            c=read(path)
            if not c['valid_single']:
                assert item['values'][i]==0.
                continue
            sil[i]=c['sil']
            score=read(k6/'occt'/sid/(sha+'.json'))
            assert score['ref']==refs[sid] and score['valid_single']
            assert item['values'][i]==score['iou']
            n_scored+=1
        band=[i for i in sil if sil[i]>=max(sil.values())-policy['tau_sil']]
        assert seal['band']==band and item['band_size']==len(band)
        assert max((item['values'][i] for i in band),default=0.)==item['metrics']['oracle_inside']
    result['input_sha256']=digest(source)
    result['band_loss']['verification']='Verified all 360 slots against A candidate digests, saved band membership and OCCT records for valid solids.'
    result['occt_records']=n_scored
    publish(k6/'summary_60.json',result)
    assert (root/'dev_union/sealed.json').is_file() and (root/'pairwise/policy.json').is_file()
    for program in ('dev_union.py','dev_pairwise.py'):
        subprocess.run([sys.executable,'-B',str(Path(__file__).with_name(program))],check=True)
    assert read(root/'dev_union/report_60.json')['dev_k6_sha256']==digest(source)
    assert read(root/'pairwise/report.json')['source_sha']==digest(source)
    print('verified',n_scored,flush=True)

if __name__=='__main__':
    main()

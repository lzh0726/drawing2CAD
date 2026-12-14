"""Join frozen selection manifests and independently score their union on CPU."""
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'voxel_selected'
PILOT=ROOT.parent/'strategy_pilot_v1'
ORIG=Path('/data/lzh/vllm_rft')
GEOM='e01d4ba71fff9782e364c5ad81801a50ff45ec1df0d9e7e555335d6cb1a9fa8d'
SOURCES={'v1':PILOT/'evaluation/sealed_choices.json','v2':ROOT/'new_choices.json',
         'v3':ROOT/'face_v3/new_choices.json'}

def sha(data):return hashlib.sha256(data).hexdigest()
def read(path):return json.loads(path.read_bytes())
def write(path,record):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record,sort_keys=True,allow_nan=False))
    tmp.replace(path)


def install_sandbox(output=OUT, resolutions=(160,256)):
    sandbox=output/'sandbox';sandbox.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(ORIG/'cad_worker_bridge.py',sandbox/'cad_worker_bridge.py')
    source=(ORIG/'cad_worker_a6000.py').read_bytes()
    assert sha(source)==GEOM
    text=source.decode()
    insert='def main():\n'
    assert text.count(insert)==1
    lib=(ROOT/'voxel_measure.py').read_text()
    assert lib.count('for res in [160,256]:')==1
    lib=lib.replace('for res in [160,256]:','for res in '+repr(list(resolutions))+':')
    text=text.replace(insert,lib+'\n\n'+insert)
    statement='report["metrics"] = compare_shapes(shape, truth, cq)'
    assert text.count(statement)==1
    text=text.replace(statement,'report["voxel"] = voxel_measure(shape, truth, cq)')
    (sandbox/'cad_worker_a6000.py').write_text(text)
    sys.path.insert(0,str(sandbox))
    from cad_worker_bridge import sandbox_run
    return sandbox_run


def main():
    os.umask(0o077)
    sandbox_run=install_sandbox()
    manifest={r['id']:r for r in (json.loads(s) for s in (PILOT/'manifest_score.jsonl').read_text().splitlines())}
    assert len(manifest)==24
    choices={k:read(v)['choices'] for k,v in SOURCES.items()}
    assert all(set(x)==set(manifest) for x in choices.values())
    picks={}
    jobs={}
    for method,rows in choices.items():
        picks[method]={}
        for sid,arms in rows.items():
            picks[method][sid]={}
            for arm in 'AB':
                slot=arms[arm]
                candidate=read(PILOT/'evaluation/candidates'/sid/(slot+'.json'))
                assert candidate['id']==sid and candidate['slot']==slot
                key=candidate['code_sha256'];assert sha((candidate['code'] or '').encode())==key
                score=read(PILOT/'evaluation/metrics'/sid/(key+'.json'))
                assert score['truth_sha256']==manifest[sid]['reference_sha256'] and score['code_sha256']==key
                picks[method][sid][arm]={'code_sha256':key,'slot':slot}
                jobs[sid,key]=(candidate['code'],bool(score['score']['valid_single']))
    write(OUT/'selection_manifest.json',dict(choices=picks,sources_sha256={k:sha(v.read_bytes()) for k,v in SOURCES.items()},
                                            n_cases=len(manifest),n_unique=len(jobs),geometry_worker_sha256=GEOM,
                                            voxel_worker_sha256=sha((ROOT/'voxel_measure.py').read_bytes())))
    if '--all-eligible' in sys.argv:
        eligible={}
        for sid in manifest:
            eligible[sid]={}
            for path in sorted((PILOT/'evaluation/candidates'/sid).glob('*.json')):
                c=read(path)
                if c['visual_score'] is None or not c['visual_single']:
                    continue
                key=c['code_sha256']
                assert c['id']==sid and c['slot']==path.stem and sha(c['code'].encode())==key
                old=read(PILOT/'evaluation/metrics'/sid/(key+'.json'))
                assert old['truth_sha256']==manifest[sid]['reference_sha256'] and old['code_sha256']==key
                if not old['score']['valid_single']:
                    continue
                eligible[sid][path.stem]=key
                jobs[sid,key]=(c['code'],True)
        write(OUT/'eligible_manifest.json',dict(eligible=eligible,n_cases=len(manifest),n_unique=len(jobs)))
    def measure(item):
        (sid,key),(code,valid)=item
        path=OUT/'receipts'/sid/(key+'.json')
        if path.exists():
            cache=read(path)
            assert cache['code_sha256']==key and cache['truth_sha256']==manifest[sid]['reference_sha256']
            return
        step=Path(manifest[sid]['step_path']).read_bytes()
        assert sha(step)==manifest[sid]['reference_sha256']
        record=dict(id=sid,code_sha256=key,truth_sha256=sha(step),valid_single=valid)
        if valid:
            result=sandbox_run(dict(code=code,truth_b64=base64.b64encode(step).decode()),timeout=600)
            assert result['valid_single']==valid and 'voxel' in result,(sid,key,result.get('error'))
            record['voxel']=result['voxel']
        write(path,record)

    sorted_jobs=sorted(jobs.items(),key=lambda it:not it[0][0].startswith(('127320d8','0a563a7d')))
    print('jobs',len(jobs),flush=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        tasks={pool.submit(measure,item):item[0] for item in sorted_jobs}
        for i,task in enumerate(as_completed(tasks)):
            task.result()
            print('completed',i+1,'of',len(jobs),*tasks[task],flush=True)


if __name__=='__main__': main()

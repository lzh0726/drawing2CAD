"""Check the two sealed choices with a second geometry kernel. No re-selection."""
import base64
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

from bench_manifest import RUN, SIM, ROOT, read, publish, lines
from stage0_calibrate import CEIL, POLICY, loadmod

HERE = Path(__file__).resolve().parent
OUT = RUN/'judge_diagnostics'
sys.path.append(str(SIM/'diagnostics_1212/selector_audit_v1'))
from run_selected_voxels import install_sandbox


def sha(data):
    return hashlib.sha256(data).hexdigest()


def records(pairs, split):
    ids = {row['id'] for row in pairs}
    extract = loadmod('code_policy', POLICY).extract_code
    codes = {}
    if split=='heldout':
        refs = {r['id']:r for r in lines(SIM/'phase1_cases.jsonl') if r['split']=='dev_mine'}
        for r in lines(CEIL/'blind_candidates.jsonl'):
            if r['id'] in ids:
                codes[r['id'],r['key']] = r['code']
        for sid in ids:
            for gen in ('gen_000','gen_014'):
                for stage in read(SIM/'phase1'/sid/gen/'scored.json')['stages'].values():
                    if stage['score']['valid_single']:
                        code = extract(stage['text']).strip()
                        codes[sid, sha(code.encode())] = code
    else:
        rft = ROOT/'runs/rft_iter1'
        refs = {r['id']:r for r in lines(rft/'train_pilot_3k.jsonl')}
        assert ids <= set(read(RUN/'stage0/rft_confirmation_protocol.json')['ids'])
        for sid in ids:
            for f in (rft/'rollout/candidates'/sid).glob('*.json'):
                try:
                    code=extract(read(f)['payload']['answer']).strip()
                except (SyntaxError, ValueError):
                    continue
                codes[sid, sha(code.encode())] = code
    for item in pairs:
        sid = item['id']
        step = Path(refs[sid]['step_path']).resolve()
        assert step.is_relative_to(ROOT/'datasets/zero_to_cad/assets/train')
        truth = step.read_bytes()
        if split=='heldout':
            assert sha(truth)==refs[sid]['step_sha256']
        for method in ('old','new'):
            key = item[method]['key']
            code = codes[sid,key].strip()
            assert sha(code.encode())==key
            yield sid,method,key,code,truth


def main(split):
    os.umask(0o077)
    source=read(OUT/(split+'.json'))
    pairs=source['changed_pairs']
    if split=='rft':
        pairs=[r for r in pairs if abs(r['delta'])>=.18 or min(r['old']['iou'],r['new']['iou'])<.10]
    directory=OUT/(split+'_voxel')
    sandbox=install_sandbox(HERE/'independent_geometry',(160,256))
    def measure(record):
        sid,method,key,code,truth=record
        path=directory/sid/(method+'.json')
        if path.exists():
            result=read(path)
            assert result['key']==key and result['truth']==sha(truth)
            return
        raw=sandbox(dict(code=code,truth_b64=base64.b64encode(truth).decode()),timeout=600)
        assert raw['valid_single'] and 'voxel' in raw
        publish(path,dict(id=sid,key=key,truth=sha(truth),voxel=raw['voxel']))
    jobs=list(records(pairs,split))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n,_ in enumerate(pool.map(measure,jobs),1):
            publish(directory/'progress.json',dict(done=n,total=len(jobs)))
    checks=[]
    for item in pairs:
        out={'id':item['id'],'official_delta':item['delta']}
        for name in ('old','new'):
            v=read(directory/item['id']/(name+'.json'))['voxel']
            out[name]={'official':item[name]['iou'],'160':v['by_resolution']['160']['norm'],
                       '256':v['by_resolution']['256']['norm'],
                       'open_edges':sum(v[k]['open_or_nonmanifold_edges'] for k in ('pred_mesh','truth_mesh'))}
        out['voxel_delta']=out['new']['256']-out['old']['256']
        checks.append(out)
    publish(OUT/(split+'_voxel_check.json'),{'split':split,'n':len(checks),'checked':checks})


if __name__=='__main__':
    if sys.argv[1] not in ('heldout','rft'):
        raise ValueError('Unknown split')
    main(sys.argv[1])

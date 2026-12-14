"""Materialize image-only manifests from the pinned split evidence; never open sealed test data."""
import hashlib
import json
import os
import threading
from pathlib import Path

ROOT = Path('/data/lzh')
RUN = ROOT / 'runs/cad_evoopt_v1'
MAN = RUN / 'manifests'
SIM = ROOT / 'runs/sim_sft_v1'

def read(path):
    return json.loads(path.read_bytes())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path, data, immutable=False):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if immutable and path.exists():
        if path.read_bytes() != data:
            raise ValueError('Pinned data changed: ' + path.name)
        return
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    with tmp.open('wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)

def publish(path, value):
    write(path, (json.dumps(value, indent=2, allow_nan=False)+'\n').encode())

def lines(path):
    return [json.loads(x) for x in path.read_bytes().splitlines() if x.strip()]

def jsonl(path, rows):
    write(path, b''.join((json.dumps(x, separators=(',',':'))+'\n').encode() for x in rows), True)

def prepare():
    audit = read(SIM/'split_audit.json')
    p1 = SIM/'phase1_cases.jsonl'
    val = ROOT/'runs/rft_iter1/val_gate_60_local.jsonl'
    if (audit['status']!='passed' or any(audit['intersections'].values()) or
            min(audit['dev_step_byte_identical'],audit['val_step_byte_identical'])!=60 or
            digest(p1)!=audit['phase1_cases_sha256'] or digest(val)!=audit['val_manifest_sha256']):
        raise RuntimeError('Original split provenance mismatch')
    frozen = ROOT/'rsi/readonly_eval/splits'
    cohorts = {'dev':[r for r in lines(p1) if r['split']=='dev_evolve'], 'val':lines(val)}
    seen, images, refs = set(), [], []
    for split, group in cohorts.items():
        expected = {r['id'] for r in lines(frozen/('dev_evolve.jsonl' if split=='dev' else 'val_gate.jsonl'))}
        if len(group)!=60 or len(expected)!=60 or {r['id'] for r in group}!=expected or seen & expected:
            raise RuntimeError('Cohort IDs differ')
        seen.update(expected)
        subset = []
        for r in group:
            sid = r['id']
            step = frozen/(split+'_steps')/(sid+'.step')
            if Path(r['step_path'])!=step or not step.is_file():
                raise ValueError('Reference mismatch')
            if len(r['images'])!=8:
                raise ValueError('Incomplete views')
            for i, raw in enumerate(r['images']):
                p = Path(raw)
                if not (p.is_relative_to(SIM/'assets') or p.is_relative_to(ROOT/'datasets/zero_to_cad/assets')):
                    raise ValueError('Unexpected image root')
                if p.resolve()!=p or p.name!=f'{sid}_{i}.png' or not p.is_file():
                    raise ValueError('Unordered or missing image')
            subset.append({'id':sid, 'images':r['images']})
            refs.append({'id':sid,'split':split,'step_path':str(step),'step_sha256':digest(step)})
        jsonl(MAN/f'image_{split}.jsonl', subset)
        images.extend(subset)
    jsonl(MAN/'bench.jsonl', images)
    jsonl(MAN/'bench_refs.jsonl', refs)
    publish(RUN/'manifest_audit.json', {'dev':60,'val':60,'overlap':0,
            'sealed_test_exclusion_source':digest(SIM/'split_audit.json'),'blind_manifest':digest(MAN/'bench.jsonl'),
            'reference_manifest':digest(MAN/'bench_refs.jsonl'),'view_order':list(range(8))})

if __name__=='__main__':
    os.umask(0o077)
    prepare()

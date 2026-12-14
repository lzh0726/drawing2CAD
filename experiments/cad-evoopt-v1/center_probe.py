"""Measure eight-view registration on the first 48 frozen Dev-Mine calibration IDs."""
import base64
import hashlib
import importlib.util
import inspect
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from bench_manifest import ROOT, RUN, SIM, digest, lines, publish, read, write
from vista_judge import rgb

OUT = RUN / 'iteration2/center'
TRAIN = ROOT / 'datasets/zero_to_cad/assets/train'


def projection_boxes(vertices, axes):
    """Rows are [dx, dy, width, height]. Axes are the renderer's (right, up, fwd)."""
    import numpy as np
    xyz = np.asarray(vertices, dtype=float)
    xyz = xyz - (xyz.max(axis=0) + xyz.min(axis=0)) / 2
    result = []
    for right, up, _ in axes:
        uv = xyz @ np.stack((right, -up), axis=1)
        lo, hi = uv.min(axis=0), uv.max(axis=0)
        result.append([*((lo+hi)/2), *(hi-lo)])
    return np.asarray(result)


def image_boxes(paths):
    """Keep VISTA's original background threshold, without recentering the crop."""
    if len(paths) != 8:
        raise ValueError('Expected 8 views')
    result = []
    for path in paths:
        x = np.asarray(rgb(path), dtype=np.float32)
        if x.shape[:2] != (256, 256):
            raise ValueError('Expected original 256 px square views')
        bg = np.concatenate([v.reshape(-1, 3) for v in
                             (x[:3,:3], x[-3:,:3], x[:3,-3:], x[-3:,-3:])]).mean(axis=0)
        ys, xs = np.where(np.sum((x-bg)**2, axis=2) > 1600)
        if not len(xs):
            raise ValueError('Empty mask')
        result.append([(xs.min()+xs.max()+1-256)/2, (ys.min()+ys.max()+1-256)/2,
                       np.ptp(xs)+1, np.ptp(ys)+1])
    return np.asarray(result)


def center_error(target, candidate):
    """Mean absolute center error in target pixels after ONE global max-span fit."""
    a, b = np.asarray(target, float), np.asarray(candidate, float)
    for x in (a, b):
        if x.shape != (8, 4) or not np.isfinite(x).all() or (x[:,2:] <= 0).any():
            raise ValueError('Invalid eight-view projection')
    return float(np.abs(a[:,:2] - b[:,:2]*(a[:,2:].max()/b[:,2:].max())).mean())


def patch_worker(source):
    """Add a measurement to a private copy only, retaining sandbox code validation."""
    helper = inspect.getsource(projection_boxes) + '''
def center_boxes(shape):
    from render_8views import tessellate_shape, DEFAULT_CAM_DIRS, _camera_basis
    return projection_boxes(tessellate_shape(shape)[0], map(_camera_basis, DEFAULT_CAM_DIRS)).tolist()

'''
    replacements = {
        'def main():\n': helper + 'def main():\n',
        '        imported = cq.importers.importStep("/work/input.step")\n':
            '''        imported = cq.importers.importStep("/work/input.step")
        if request.get("audit_projection"):
            shape, _ = extract_shape(imported, cq)
            print(json.dumps({"boxes": center_boxes(shape)}))
            return
''',
        '            report = describe(shape)\n':
            '''            report = describe(shape)
            if request.get("audit_projection"):
                report["boxes"] = center_boxes(shape)
''',
    }
    for marker, modified in replacements.items():
        if source.count(marker) != 1:
            raise ValueError('Unexpected worker layout: ' + marker.strip())
        source = source.replace(marker, modified)
    return source


def sandbox():
    src = Path(__file__).resolve().parent / 'geometry_sandbox'
    private = OUT/'sandbox'
    bridge = private/'cad_worker_bridge.py'
    worker = patch_worker((src/'cad_worker_a6000.py').read_text())
    compile(worker, 'cad_worker_a6000.py', 'exec')
    write(private/'cad_worker_a6000.py', worker.encode(), immutable=True)
    write(bridge, (src/bridge.name).read_bytes(), immutable=True)
    spec = importlib.util.spec_from_file_location('center_bwrap', bridge)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sample():
    manifest = SIM/'phase1_cases.jsonl'
    receipt = read(SIM/'split_audit.json')
    if (receipt['status'] != 'passed' or any(receipt['intersections'].values())
            or digest(manifest) != receipt['phase1_cases_sha256']):
        raise ValueError('Development split mismatch')
    mine = {r['id']:r for r in lines(manifest) if r['split'] == 'dev_mine'}
    ids = sorted(mine, key=lambda k: hashlib.sha256(('evoopt-v1-stage0-seed42:'+k).encode()).hexdigest())
    if len(mine) != 200 or ids[:48] != read(RUN/'stage0/protocol.json')['splits']['calibration'][:48]:
        raise ValueError('Calibration order mismatch')
    return [mine[sid] for sid in ids[:48]]


def probe(row, bridge):
    sid, step = row['id'], Path(row['step_path']).resolve()
    paths = [Path(p).resolve() for p in row['images']]
    if (not step.is_relative_to(TRAIN) or len(paths) != 8 or
            any(not p.is_relative_to(TRAIN) or p.name != f'{sid}_{i}.png' for i,p in enumerate(paths))):
        raise ValueError('Unexpected calibration asset')
    raw = step.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row['step_sha256']:
        raise ValueError('STEP digest mismatch')
    target = image_boxes(paths)
    req = dict(step_b64=base64.b64encode(raw).decode(), audit_projection=True)
    boxes = np.asarray(bridge.sandbox_run(req, timeout=90)['boxes'])
    error = center_error(target, boxes)
    scale = target[:,2:].max()/boxes[:,2:].max()
    return dict(id=sid, per_view_mae=float(np.abs(target[:,:2]).mean()), bbox_mae=error,
                max_abs_offset=float(np.abs(target[:,:2]).max()),
                bbox_max_error=float(np.abs(target[:,:2]-boxes[:,:2]*scale).max()),
                span_mae=float(np.abs(target[:,2:]-boxes[:,2:]*scale).mean()))


def summary(rows):
    if not rows:
        return {'n':0}
    return dict(n=len(rows), improved=sum(r['bbox_mae'] < r['per_view_mae'] for r in rows),
                all_centers_within_2px=sum(r['bbox_max_error'] <= 2 for r in rows),
                **{k:float(np.mean([r[k] for r in rows])) for k in ('per_view_mae','bbox_mae','span_mae')})


def main():
    os.umask(0o077)
    items = sample()
    bridge = sandbox()
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(lambda r: probe(r, bridge), items))
    report = dict(scope='First 48 Dev-Mine calibration IDs. Centers in 256px input images. No reranking.',
                  worker_sha256=digest(OUT/'sandbox/cad_worker_a6000.py'), probe_sha256=digest(Path(__file__)),
                  all=summary(rows), offset_ge_4px=summary([r for r in rows if r['max_abs_offset'] >= 4]))
    publish(OUT/'report.json', dict(report, cases=rows))
    print(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    main()

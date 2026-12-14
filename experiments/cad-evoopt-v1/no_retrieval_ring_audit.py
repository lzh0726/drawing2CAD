"""One-way Dev60 rim diagnostics. Only a sealed detector run may enter the audit."""
import base64
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import inspect
import os
from pathlib import Path

import numpy as np
import center_probe as cp
from bench_manifest import MAN, ROOT, RUN, digest, lines, publish, read
from iter2_joint import pin
from iter27_planes import SCREEN

SRC = RUN/'no_retrieval/dev_ring_v1'
OUT = RUN/'no_retrieval/dev_ring_diag_v1'
STEPS = ROOT/'rsi/readonly_eval/splits/dev_steps'


def geometry(shape):
    """Injected into a private copy of the sandbox, only for STEP diagnostics."""
    import numpy as np
    from render_8views import tessellate_shape, DEFAULT_CAM_DIRS, _camera_basis
    xyz = np.asarray(tessellate_shape(shape)[0], float)
    center = (xyz.max(0)+xyz.min(0))/2
    axes = list(map(_camera_basis, DEFAULT_CAM_DIRS))
    arcs = []
    for edge in shape.Edges():
        if edge.geomType() != 'CIRCLE':
            continue
        curve = edge._geomAdaptor()
        circle = curve.Circle()
        n = np.array(circle.Axis().Direction().Coord())
        axis = int(np.argmax(abs(n)))
        if np.linalg.norm(np.delete(n, axis)) > 1e-5:
            continue
        p = np.array(circle.Location().Coord())
        lo, hi = curve.FirstParameter(), curve.LastParameter()
        # Traverse counterclockwise in the two remaining world coordinates,
        # including circles whose local normal points along a negative axis.
        start = lo if n[axis]*(1,-1,1)[axis] > 0 else hi
        x,y = np.delete(np.array(curve.Value(start).Coord())-p, axis)
        arcs.append([axis, (p-center).tolist(), circle.Radius(), float(np.arctan2(y,x)), hi-lo])
    return dict(arcs=arcs, boxes=projection_boxes(xyz, axes).tolist(),
                cameras=np.array([[r,-np.asarray(u)] for r,u,_ in axes]).tolist())


def sandbox():
    old, folder = cp.patch_worker, cp.OUT
    def patch(src):
        text = old(src)
        marker = 'print(json.dumps({"boxes": center_boxes(shape)}))'
        assert text.count(marker) == text.count('def main():\n') == 1
        text = text.replace('def main():\n', inspect.getsource(geometry)+'\n\ndef main():\n')
        return text.replace(marker, 'print(json.dumps(geometry(shape)))')
    cp.OUT, cp.patch_worker = OUT, patch
    try:
        return cp.sandbox()
    finally:
        cp.OUT, cp.patch_worker = folder, old


def merge(arcs, scale):
    """Take the union, not the sum, of angular spans of coincident arcs."""
    groups = []
    turn = 2*np.pi
    for axis,center,radius,start,sweep in arcs:
        c,r = np.array(center)*scale, radius*scale
        if r < 5:
            continue
        for a,p,q,intervals in groups:
            if a == axis and abs(q-r) <= .05 and np.linalg.norm(c-p) <= .05:
                break
        else:
            intervals = []
            groups.append((axis,c,r,intervals))
        lo = start % turn
        hi = lo+min(sweep,turn)
        intervals.append((lo,min(hi,turn)))
        if hi > turn:
            intervals.append((0.,hi-turn))
    rings = []
    for axis,c,r,intervals in groups:
        end = covered = 0.
        for lo,hi in sorted(intervals):
            covered += max(0.,hi-max(end,lo))
            end = max(end,hi)
        if covered >= .95*turn:
            rings.append(dict(axis=axis,center=c.tolist(),radius=r,coverage=covered/turn))
    return rings,len(groups)-len(rings)


def errors(pred,truth):
    axis = pred['axis']
    d = np.subtract(pred['center'],truth['center'])
    dr = pred['radius']-truth['radius']
    uv = SCREEN@d
    # RMS error for corresponding points around the projected rims. The
    # center/radius cross term integrates to zero over a complete circle.
    basis = np.delete(SCREEN,axis,axis=2)
    residual = (uv**2).sum(1)+.5*dr**2*(basis**2).sum((1,2))
    return dict(center3d=float(np.linalg.norm(d)),in_plane=float(np.linalg.norm(np.delete(d,axis))),
                height=abs(float(d[axis])),radius=abs(float(dr)),
                projected_center=float(np.sqrt((uv**2).sum(1).mean())),
                projected_rim=float(np.sqrt(residual.mean())))


def match(pred,truth,tolerance):
    # At most 10 predictions. An augmenting path avoids double-counting one
    # STEP rim, including when adjacent concentric rims have similar radii.
    candidates = []
    for p in pred:
        choices = {j:errors(p,t) for j,t in enumerate(truth) if t['axis']==p['axis']}
        candidates.append({j:e for j,e in sorted(choices.items(),key=lambda v:v[1]['projected_rim'])
                           if e['center3d'] <= tolerance and e['radius'] <= 2.})
    owner = {}
    def insert(i,seen):
        for j in candidates[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or insert(owner[j],seen):
                owner[j] = i
                return True
        return False
    for i in sorted(range(len(pred)),key=lambda k:-pred[k]['confidence']):
        insert(i,set())
    return [candidates[i][j] for j,i in owner.items()]


def summarize(rows,threshold,tolerance):
    count = found = reference = 0
    matched = []
    for row in rows:
        predictions = [p for p in row['predictions'] if p['confidence'] >= threshold]
        count += len(predictions)
        found += bool(predictions)
        reference += len(row['truth'])
        matched.extend(match(predictions,row['truth'],tolerance))
    stats = {}
    for field in matched[0] if matched else []:
        data = [e[field] for e in matched]
        stats[field] = dict(mae=float(np.mean(data)),median=float(np.median(data)),
                            p95=float(np.quantile(data,.95)))
    return dict(confidence_min=threshold,center_max_px=tolerance,radius_max_px=2,
                cases_with_detection=found,predicted=count,matched=len(matched),unmatched=count-len(matched),
                precision=len(matched)/count if count else None,step_rims=reference,
                all_step_coverage=len(matched)/reference if reference else None,matched_error_px=stats)


def main():
    seal = read(SRC/'sealed.json')
    assert seal['protocol'] == digest(SRC/'protocol.json')
    protocol = read(SRC/'protocol.json')
    assert protocol['retrieval'] is False and protocol['dataset']=='Dev-Evolve 60'
    assert protocol['manifest'] == digest(MAN/'image_dev.jsonl')
    rows = lines(MAN/'image_dev.jsonl')
    assert len(rows)==len(seal['rows'])==60 and set(seal['rows'])=={r['id'] for r in rows}
    predictions = {}
    for row in rows:
        i = row['id']
        path = SRC/'blind'/(i+'.json')
        assert digest(path)==seal['rows'][i]
        obj = read(path)
        assert obj['id']==i and obj['protocol']==seal['protocol'] and isinstance(obj['rings'],list)
        predictions[i] = obj['rings']
    bridge = sandbox()
    step = {i:STEPS/(i+'.step') for i in predictions}
    assert all(p.resolve()==p and p.parent==STEPS for p in step.values())
    hashes = {i:digest(p) for i,p in step.items()}
    pin(OUT/'protocol.json',dict(source=digest(SRC/'sealed.json'),images=digest(MAN/'image_dev.jsonl'),
        steps=hashes,script=digest(Path(__file__)),sandbox={p.name:digest(p) for p in (OUT/'sandbox').glob('*.py')},
        merge='same axis, radius and center within 0.05px, union >=95% of circle, radius >=5px',
        match='one-to-one, same axis, 3D center <=3px (strict <=2px), radius <=2px'))
    h = digest(OUT/'protocol.json')
    def one(row):
        i = row['id']
        dst = OUT/'diagnostics'/(i+'.json')
        if not dst.exists():
            blob = step[i].read_bytes()
            assert hashlib.sha256(blob).hexdigest()==hashes[i]
            req = dict(step_b64=base64.b64encode(blob).decode(),audit_projection=True)
            result = bridge.sandbox_run(req,timeout=135)
            assert np.allclose(result['cameras'],SCREEN,atol=1e-6)
            boxes = np.array(result['boxes'])
            images = cp.image_boxes(row['images'])
            scale = float(images[:,2:].max()/boxes[:,2:].max())
            rings,partial = merge(result['arcs'],scale)
            pin(dst,dict(id=i,protocol=h,predictions=predictions[i],truth=rings,
                         excluded_partial=partial,px_per_unit=scale,center_mae_px=cp.center_error(images,boxes)))
        data = read(dst)
        assert data['protocol']==h and data['id']==i
        return data
    with ThreadPoolExecutor(6) as pool:
        cases = list(pool.map(one,rows))
    pin(OUT/'summary.json',dict(status='completed',dataset='Dev-Evolve 60',n=len(cases),protocol=h,
        note='Reference coverage includes hidden rims. Errors are conditional on matching. No feedback to detection.',
        excluded_partial=sum(r['excluded_partial'] for r in cases),
        mean_projection_center_mae_px=float(np.mean([r['center_mae_px'] for r in cases])),
        groups=[summarize(cases,t,z) for t in (.85,.72) for z in (3.,2.)]))


if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'audit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()

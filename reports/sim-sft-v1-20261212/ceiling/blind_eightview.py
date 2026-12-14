"""Rank visible 8-view CAD candidates without looking at any reference geometry."""
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import sys
from threading import Lock

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, '/data/lzh/vllm_rft')
from cad_worker_bridge import sandbox_run

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'visual_scores'
SIZE = 128
SOURCE_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def atomic(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(path)


def describe(im):
    im = im.convert('RGBA')
    canvas = Image.new('RGBA', im.size, 'white')
    canvas.alpha_composite(im)
    im = canvas.convert('RGB')
    x = np.asarray(im, dtype=np.float32)
    corners = [x[:3, :3], x[:3, -3:], x[-3:, :3], x[-3:, -3:]]
    bg = np.concatenate([c.reshape(-1, 3) for c in corners]).mean(axis=0)
    mask = ((x - bg) ** 2).sum(axis=2) > 40 ** 2
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError('empty_view')
    box = (int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1))
    w, h = box[2]-box[0], box[3]-box[1]
    nw, nh = (max(1, round(SIZE*d/max(w, h))) for d in (w, h))
    offset = ((SIZE-nw)//2, (SIZE-nh)//2)
    normalized = Image.new('L', (SIZE, SIZE), 0)
    normalized.paste(Image.fromarray(mask.astype('uint8')*255).crop(box)
                     .resize((nw, nh), Image.Resampling.BILINEAR), offset)
    sil = np.asarray(normalized) > 127
    gray = Image.new('L', (SIZE, SIZE), 255)
    gray.paste(im.convert('L').crop(box).resize((nw, nh), Image.Resampling.BILINEAR), offset)
    pixels = np.asarray(gray).astype('int16')
    gx = np.abs(np.diff(pixels, axis=1, append=pixels[:, -1:]))
    gy = np.abs(np.diff(pixels, axis=0, append=pixels[-1:]))
    # Exclude silhouette transitions already measured by IoU.
    inside = np.asarray(Image.fromarray(sil.astype('uint8')).filter(ImageFilter.MinFilter(5))) > 0
    edges = (np.maximum(gx, gy) >= 24) & inside
    dilated = np.asarray(Image.fromarray(edges.astype('uint8')).filter(ImageFilter.MaxFilter(7))) > 0
    return sil, w/h, edges, dilated


def compare(a, b):
    sil = np.count_nonzero(a[0] & b[0]) / np.count_nonzero(a[0] | b[0])
    aspect = min(a[1], b[1])/max(a[1], b[1])
    n, m = np.count_nonzero(a[2]), np.count_nonzero(b[2])
    if n and m:
        recall = np.count_nonzero(a[2] & b[3]) / n
        precision = np.count_nonzero(b[2] & a[3]) / m
        edge = 2*precision*recall / (precision+recall) if precision+recall else 0.0
    else:
        edge = float(n == m)
    return [sil, aspect, edge]


@lru_cache(maxsize=24)
def targets(paths):
    if len(set(paths)) != 8 or len(paths) != 8:
        raise ValueError('expected eight distinct source views')
    out = []
    img_hashes = []
    for p in paths:
        content = Path(p).read_bytes()
        img_hashes.append(hashlib.sha256(content).hexdigest())
        with Image.open(io.BytesIO(content)) as im:
            out.append(describe(im))
    return out, img_hashes


def evaluate(row):
    name, key, code = row['id'], row['key'], row['code']
    cache_file = CACHE / name / (key+'.json')
    if cache_file.exists():
        cached = json.loads(cache_file.read_bytes())
        if cached['script_sha256'] != SOURCE_HASH:
            raise ValueError('scorer changed')
        return cached
    out = dict(id=name, key=key, score=None, valid_single=False, script_sha256=SOURCE_HASH)
    if code:
        result = sandbox_run(dict(exec_render=True, render_views=True, code=code, cand_timeout=150), timeout=170)
        report = result.get('report', {})
        out['valid_single'] = bool(report.get('valid_single'))
        out['valid_any'] = bool(report.get('valid'))
        pngs = result.get('pngs_b64') or []
        if len(pngs) == 8:
            ref, out['target_sha256'] = targets(tuple(row['images']))
            by_view = []
            for desc, png in zip(ref,pngs):
                with Image.open(io.BytesIO(base64.b64decode(png,validate=True))) as im:
                    by_view.append(compare(desc, describe(im)))
            vals = np.array(by_view).mean(axis=0)
            out.update(status='ok', views=by_view, silhouette=float(vals[0]),
                       bbox_aspect=float(vals[1]), internal_edges=float(vals[2]),
                       score=float(np.dot(vals,[0.70,0.15,0.15])))
        else:
            out.update(status=result.get('failure_kind') or 'no_eight_views',
                       error=(result.get('error') or '')[:250])
    else:
        out.update(status='no_code', valid_any=False)
    cache_file.parent.mkdir(exist_ok=True)
    atomic(cache_file,out)
    return out


def main():
    rows = [json.loads(s) for s in (ROOT/'blind_candidates.jsonl').read_text().splitlines()]
    if len({(r['id'],r['key']) for r in rows}) != len(rows):
        raise ValueError('duplicate candidates')
    CACHE.mkdir(exist_ok=True)
    results = {}
    with ThreadPoolExecutor(max_workers=14) as pool:
        futures = [pool.submit(evaluate,row) for row in rows]
        for fut in as_completed(futures):
            rec = fut.result()
            results[rec['id'],rec['key']] = rec
            if len(results) % 20 == 0:
                print(f'{len(results)}/{len(rows)}', flush=True)
    path = ROOT/'blind_scores.jsonl'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(results[r['id'],r['key']],allow_nan=False)+'\n' for r in rows))
    tmp.replace(path)
    print('complete',len(results))


if __name__ == '__main__':
    main()

"""Image-only eight-view scoring. Distances and tolerances use a 128-pixel canvas."""
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def rgb(source):
    if isinstance(source, Image.Image):
        image = source.convert("RGBA")
    else:
        with Image.open(BytesIO(source) if isinstance(source, bytes) else source) as raw:
            image = raw.convert("RGBA")
    white = Image.new("RGBA", image.size, "white")
    return Image.alpha_composite(white, image).convert("RGB")


def describe(source):
    image = rgb(source)
    x = np.asarray(image, dtype=np.float32)
    bg = np.concatenate([v.reshape(-1, 3) for v in
                         (x[:3,:3], x[-3:,:3], x[:3,-3:], x[-3:,-3:])]).mean(axis=0)
    mask = np.sum((x - bg) ** 2, axis=2) > 1600
    ys, xs = np.where(mask)
    if not len(xs):
        raise ValueError("blank view")
    box = (int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1))
    w, h = box[2]-box[0], box[3]-box[1]
    shape = (max(1, round(128*w/max(w,h))), max(1, round(128*h/max(w,h))))
    offset = ((128-shape[0])//2, (128-shape[1])//2)

    def align(im, fill):
        out = Image.new("L", (128, 128), fill)
        out.paste(im.crop(box).resize(shape, Image.Resampling.BILINEAR), offset)
        return out

    silhouettes = align(Image.fromarray(mask.astype("uint8")*255), 0)
    sil = np.asarray(silhouettes) > 127
    inside = np.asarray(silhouettes.filter(ImageFilter.MinFilter(5))) > 200
    gray = np.asarray(align(image.convert("L"), 255), dtype=np.float64)
    padded = np.pad(gray, 1, mode="edge")
    gx = (padded[:-2,2:]+2*padded[1:-1,2:]+padded[2:,2:]
          -padded[:-2,:-2]-2*padded[1:-1,:-2]-padded[2:,:-2])/8
    gy = (padded[2:,:-2]+2*padded[2:,1:-1]+padded[2:,2:]
          -padded[:-2,:-2]-2*padded[:-2,1:-1]-padded[:-2,2:])/8
    edge = (np.hypot(gx, gy) >= 12) & inside
    expanded = np.zeros_like(edge)
    pad = np.pad(edge, 2)
    for dy, dx in ((y, x) for y in range(-2,3) for x in range(-2,3) if x*x+y*y <= 4):
        expanded |= pad[2+dy:130+dy,2+dx:130+dx]
    return sil, inside, np.array([gx,gy]), edge, expanded, (w,h), image.size


@lru_cache(maxsize=16)
def target_views(paths):
    if len(set(paths)) != 8 or len(paths) != 8:
        raise ValueError("Expected eight ordered unique views")
    return tuple(describe(p) for p in paths)


def features(targets, rendered, physical_spans):
    if len(rendered) != 8:
        raise ValueError("Expected eight candidate renders")
    ref = target_views(tuple(map(str,targets)))
    cand = [describe(x) for x in rendered]
    # Source canvases share camera units. The forward renderer independently fits
    # each candidate view, so projected mesh extents restore relative sizes.
    ts = np.array([[w/cw,h/ch] for *_,(w,h),(cw,ch) in ref])
    cs = np.asarray(physical_spans,dtype=float)
    if cs.shape != (8,2) or not np.isfinite(cs).all() or np.min(cs) <= 0:
        raise ValueError("Need eight positive physical projection spans")
    ts = ts / ts.max()
    cs = cs / cs.max()
    views = []
    for a, b, t, c in zip(ref,cand,ts,cs):
        sil = np.count_nonzero(a[0] & b[0]) / np.count_nonzero(a[0] | b[0])
        aspect_error = float(abs(np.log((c[0]/c[1])/(t[0]/t[1]))))
        span_error = float(abs(np.log(t/c)).mean())
        area_error = float(abs(np.log(np.prod(t)/np.prod(c))))
        aspect = float(np.exp(-(aspect_error+span_error+area_error)/3))
        n,m = a[3].sum(), b[3].sum()
        recall = float((a[3]&b[4]).sum()/n) if n else 1.
        prec = float((b[3]&a[4]).sum()/m) if m else 1.
        edge = 2*recall*prec/(recall+prec) if recall+prec else 0.
        meet = a[1]&b[1]
        g,h = a[2][:,meet].flatten(), b[2][:,meet].flatten()
        ng,nh = np.linalg.norm(g),np.linalg.norm(h)
        shade = (float(np.clip(np.dot(g,h)/(ng*nh),0.,1.)) if ng*nh > 1e-8
                 else float(bool(meet.any()) and ng < 1e-4 and nh < 1e-4))
        views.append(dict(sil=float(sil),aspect=aspect,edge=edge,shade=shade,
                          aspect_error=aspect_error,edge_recall=recall,span_error=span_error))
    return views


def weighted(views, weights):
    w = np.asarray(weights, dtype=float)
    if w.shape != (4,) or (w<0).any() or not np.isclose(w.sum(),1):
        raise ValueError("weights must be a four-way convex combination")
    scores = np.array([[v[k] for k in ("sil","aspect","edge","shade")] for v in views]) @ w
    worst = np.argsort(scores,kind="stable")[:3].tolist()
    return dict(score=float(0.8*scores.mean()+0.2*scores[worst[:2]].mean()),
                views=[dict(v,score=float(s)) for v,s in zip(views,scores)],worst_three=worst)


def evaluate(targets, rendered, weights, physical_spans):
    return weighted(features(targets,rendered,physical_spans),weights)


def overlay(targets, rendered):
    ref = target_views(tuple(map(str,targets)))
    if len(rendered) != 8:
        raise ValueError("Expected eight candidate renders")
    canvas = Image.new("RGB",(512,256),"white")
    for i,(a,im) in enumerate(zip(ref,rendered)):
        b = describe(im)
        out = np.full((128,128,3),250,dtype="uint8")
        out[a[0]&b[0]] = (140,140,140)
        out[a[0]&~b[0]] = (0,110,255)
        out[b[0]&~a[0]] = (255,35,35)
        out[(a[3]&~b[4]) | (b[3]&~a[4])] = (255,210,0)
        canvas.paste(Image.fromarray(out),(128*(i%4),128*(i//4)))
    buf = BytesIO()
    canvas.save(buf,format="PNG")
    return buf.getvalue()

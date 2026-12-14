"""Dev60 paired camera stress test. Keep C and union frozen, score only after sealing."""
import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
from bench_manifest import RUN, MAN, digest, read
from iter2_joint import pin, FIELDS, NORM, RAW, SCALE
from iter2_rank import registered, mask
from iter2_wire import wire_score
from vista_judge import rgb
from no_retrieval_response import SOURCE, SOURCES, cp, rows_and_records, choose

OUT = RUN/'no_retrieval/dev_frame_v1'


def policy():
    return dict(n=60, split='Dev-Evolve', script=digest(Path(__file__)),
                source=digest(SOURCE/'sealed.json'), images=digest(MAN/'image_dev.jsonl'),
                intervention='Shift masks to center with integer translation only. Same C and union. Never retrain or regenerate.',
                selector='Select C only for .4 sil + .6 wire gain >.015 and silhouette loss <=.005. Common scale for all views.',
                auto='Use zero projected offsets iff all eight observed bbox center offsets <=1px per coordinate.',
                primary='On shifted inputs, auto vs same selector with native registration: Norm gain >=.005, no Raw or Scale decrease, no new major loss. No loss on untouched inputs.',
                scope='Reranking stress test only. Both candidate sources were generated from the native images.')


def translate(paths):
    original = cp.image_boxes(paths)
    result = []
    for name, box in zip(paths, original):
        src = rgb(name)
        shift = tuple(int(x) for x in np.rint(-box[:2]))
        dst = Image.new('RGB', src.size, src.getpixel((0, 0)))
        dst.paste(src, shift)
        buffer = BytesIO()
        dst.save(buffer, format='PNG')
        data = buffer.getvalue()
        assert mask(data).sum() == mask(name).sum()
        result.append(data)
    aligned = cp.image_boxes(result)
    assert np.array_equal(original[:,2:], aligned[:,2:]) and abs(aligned[:,:2]).max() <= .5
    return result


def render(worker, code):
    r = worker.sandbox_run(dict(exec_render=True, render_views=True, code=code,
                           audit_projection=True, cand_timeout=90), timeout=150)
    assert r['report']['valid_single'] and len(r['pngs_b64']) == 8
    return [base64.b64decode(x) for x in r['pngs_b64']], np.array(r['report']['boxes'], float)


def select(paths, pair):
    offsets = abs(cp.image_boxes(paths)[:,:2])
    auto = bool(offsets.max() <= 1.)
    def evidence(rendered, center):
        png, boxes = rendered
        b = boxes.copy()
        if center:
            b[:,:2] = 0.
        sil = registered(paths, png, b)['reg']
        return sil, .4*sil + .6*wire_score(paths, png, b)
    scores, picks = {}, {}
    for mode in ('native', 'center'):
        a,b = [evidence(x, mode == 'center') for x in pair]
        scores[mode] = [a,b]
        picks[mode] = 'C' if a[0] >= b[0]-.005 and a[1] > b[1]+.015 else 'union'
    picks['auto'] = picks['center' if auto else 'native']
    return dict(max_px=float(offsets.max()), mean_px=float(offsets.mean()), recenter=auto, scores=scores, picks=picks)


def predict():
    pin(OUT/'protocol.json', policy())
    rows, records = rows_and_records()
    cp.OUT = OUT
    worker = cp.sandbox()
    def run(r):
        i = r['id']
        obs = records[i]
        t,k = choose(obs)['union']
        c, u = obs['p32']['pool']['C'], obs[t]['pool'][k]
        a = render(worker, c['code'])
        b = render(worker, u['code']) if u['sha'] != c['sha'] else a
        return i, dict(pair=[c['sha'],u['sha']], original=select(r['images'], (a,b)),
                       shifted=select(translate(r['images']), (a,b)))
    with ThreadPoolExecutor(4) as pool:
        results = dict(pool.map(run, rows))
    assert len(results) == 60
    pin(OUT/'sealed.json', dict(protocol=digest(OUT/'protocol.json'), results=results))


def score():
    assert policy() == read(OUT/'protocol.json')
    signed = read(OUT/'sealed.json')
    assert signed['protocol'] == digest(OUT/'protocol.json')
    picks = signed['results']
    parent = read(SOURCE/'sealed.json')
    data, fingerprints = {}, set()
    for tag, path in SOURCES.items():
        rec = read(path/'summary.json')
        assert rec['seal'] == parent['parents'][tag] == digest(path/'sealed.json')
        assert rec['results_sha256'] == digest(path/'paired.json')
        data[tag] = read(path/'paired.json')
        fingerprints.add(rec['scoring'])
        assert set(data[tag]) == set(picks) == set(parent['rows'])
    assert len(fingerprints) == 1 and len(picks) == 60
    ids = sorted(picks)
    pairs = {}
    for i in ids:
        t,k = parent['rows'][i]['union']
        pairs[i] = {'C':data['p32'][i]['C'], 'union':data[t][i][k]}
    idx = np.random.default_rng(42).integers(60, size=(10000,60))
    def array(keys, field):
        return np.array([pairs[i][k][field] for i,k in zip(ids,keys)], float)
    def diff(x, y):
        d = x-y
        return dict(delta=float(d.mean()), ci95=np.quantile(d[idx].mean(1),[.025,.975]).tolist(),
                    gain=int((d>1e-6).sum()), hurt=int((d< -1e-6).sum()), high_hurt=int(((y>=.78)&(d<-.08)).sum()))
    out = {}
    for variant in ('original','shifted'):
        views = [picks[i][variant] for i in ids]
        names = ('C','union','native','center','auto')
        choices = {name:[x['picks'].get(name,name) for x in views] for name in names}
        table = {}
        for name, keys in choices.items():
            v = array(keys,NORM)
            table[name] = dict(**{k:float(array(keys,k).mean()) for k in FIELDS},
                               timeouts=int(array(keys,'timeout').sum()), chose_C=keys.count('C'),
                               vs_union=diff(v,array(choices['union'],NORM)),
                               vs_native=diff(v,array(choices['native'],NORM)))
        out[variant] = dict(recenter=sum(x['recenter'] for x in views),
                            mean_px=float(np.mean([x['mean_px'] for x in views])), arms=table)
    a,b = out['shifted']['arms'], out['original']['arms']
    d = a['auto']['vs_native']
    passed = d['delta']>=.005 and d['high_hurt']==0 and all(
        q['auto'][f]>=q['native'][f] for f in (NORM,RAW,SCALE,'valid_single') for q in (a,b))
    pin(OUT/'summary.json', dict(n=60, protocol=signed['protocol'], seal=digest(OUT/'sealed.json'),
        distinct=sum(r['pair'][0]!=r['pair'][1] for r in picks.values()), passed=passed, **out))


if __name__ == '__main__':
    assert __debug__
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ['score']:
        score()
    else:
        assert len(sys.argv) == 1
        predict()
        subprocess.run([sys.executable, '-Bu', str(Path(__file__).resolve()), 'score'], check=True)

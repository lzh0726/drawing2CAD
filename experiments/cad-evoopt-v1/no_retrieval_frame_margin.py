"""Post-hoc sensitivity study on sealed selections, never applied to the fixed test."""
from pathlib import Path
import os
import cv2
import numpy as np
from bench_manifest import RUN, MAN, digest, lines, read
from iter2_rank import mask
from iter2_joint import pin, FIELDS, NORM
from no_retrieval_union import SOURCES, OUT as PARENT
from no_retrieval_frame_dev import OUT as DEV

ROOT = RUN/'no_retrieval'
OUT = ROOT/'frame_margin_v1'
SYN = ROOT/'image_center_check_v1'
JOB = ROOT/'inference/new_parts_v1'


def margin(images):
    fractions = []
    for path in images:
        m = mask(path)
        inner = cv2.erode(m, np.ones((3,3), np.uint8))
        fractions.append(1 - inner.sum()/m.sum())
    return float(np.mean(fractions))


def pick(evidence, band):
    a,b = evidence
    return 'C' if a[0] > b[0]+band and a[1] > b[1]+.015 else 'union'


def main():
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    dev = read(DEV/'sealed.json')['results']
    synthetic = read(SYN/'sealed.json')
    assert len(dev) == 60 and len(synthetic) == 8
    config = dict(dev=digest(DEV/'sealed.json'), new=digest(SYN/'sealed.json'), script=digest(Path(__file__)),
                  study='Post-hoc; keep union unless centered silhouette advantage exceeds a one-pixel inner boundary fraction and visual gain exceeds .015.',
                  images=[digest(MAN/'image_dev.jsonl'),digest(JOB/'images.jsonl')])
    pin(OUT/'protocol.json',config)
    records = {}
    for row in lines(MAN/'image_dev.jsonl'):
        i = row['id']
        band = margin(row['images'])
        # Pure translations preserve perimeter and area, so the same band applies.
        for mode in ('original','shifted'):
            v = dev[i][mode]
            decision = pick(v['scores']['center'],band) if v['recenter'] else v['picks']['native']
            records.setdefault(mode,{})[i] = dict(band=band, before=v['picks']['auto'], after=decision)
    for row in lines(JOB/'images.jsonl'):
        i = row['id']
        v = synthetic[i]
        band = margin(row['images'])
        pair = [v[x]['centered'] for x in ('C','union')]
        decision = pick([(x['reg'],x['score']) for x in pair], band) if v['centered'] else 'union'
        records.setdefault('synthetic',{})[i] = dict(band=band, before=v['decision'], after=decision)
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'), records=records))
    assert read(DEV/'summary.json')['seal'] == config['dev']
    parent = read(PARENT/'sealed.json')
    data = {}
    for tag,path in SOURCES.items():
        report = read(path/'summary.json')
        assert report['seal'] == parent['parents'][tag] == digest(path/'sealed.json')
        assert report['results_sha256'] == digest(path/'paired.json')
        data[tag] = read(path/'paired.json')
    truth = {}
    for i in dev:
        t,k = parent['rows'][i]['union']
        truth[i] = {'C':data['p32'][i]['C'],'union':data[t][i][k]}
    ref = ROOT/'smoke_evaluation/new_parts_v1'
    labels = read(ref/'summary.json')
    assert labels['protocol'] == digest(ref/'protocol.json') and labels['report'] == digest(JOB/'report.json')
    key = {(r['group'],r['side']):r for r in labels['cases']}
    for q in read(ref/'protocol.json')['cases']:
        assert q['id'] not in truth
        truth[q['id']] = key[q['group'],q['side']]
    result = {}
    for name, items in records.items():
        sides = {}
        for mode in ('before','after'):
            m = [truth[i][d[mode]] for i,d in items.items()]
            sides[mode] = dict(**{k:float(np.mean([s[k] for s in m])) for k in FIELDS},
                selected_C=sum(d[mode]=='C' for d in items.values()),timeouts=sum(bool(s['timeout']) for s in m))
        assert len(items) == (8 if name=='synthetic' else 60)
        result[name] = dict(n=len(items), **sides, delta=sides['after'][NORM]-sides['before'][NORM],
                            switches=sum(d['before']!=d['after'] for d in items.values()))
    pin(OUT/'summary.json',dict(analysis=result, protocol=config, seal=digest(OUT/'sealed.json'), exploratory=True))


if __name__=='__main__':
    main()

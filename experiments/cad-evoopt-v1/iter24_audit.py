"""Read-only, post-completion audit. No execution of predictions, image or STEP access."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path('/data/lzh/runs/cad_evoopt_v1/iteration2')
OLD, NEW = ROOT/'final500_bank80', ROOT/'final500_pose_agreement'
BANK_SHA = 'a9b47e0396b957d153a5b252839a8b4efc2b14f68b4aa4aa53a331843f2f1fe2'
NORM = 'iou_paper_normalized'
IOU = ('iou_raw', 'iou_scale_aligned', 'iou_translation_aligned', NORM)


def data(path):
    assert path.resolve() == path
    return path.read_bytes()


def digest(path):
    return hashlib.sha256(data(path)).hexdigest()


def read(path, expected=None):
    raw = data(path)
    if expected is not None:
        assert hashlib.sha256(raw).hexdigest() == expected
    return json.loads(raw)


def evidence(folder, report):
    lock = read(folder/'prediction_lock.json')
    assert lock['protocol_sha256'] == report['protocol_sha256']
    assert lock['sealed_sha256'] == report['sealed_sha256']
    p = read(folder/'protocol.json', lock['protocol_sha256'])
    seal = read(folder/'C/sealed.json', lock['sealed_sha256'])
    assert seal['stage'] == 'C' and seal['model'] == p['model'] == 'qwen4-35b'
    assert p['lora'] is False and p['topology'] == 'A_mtp' and p['references_after_seal'] is True
    assert p['metric'] == NORM and p['threshold'] == .70 and p['refs_sha256'] == report['refs_sha256']
    assert p['views'] == lock['views'] == digest(folder/'view_lock.json')
    for name, h in p['scripts'].items():
        assert re.fullmatch(r'\w+\.py', name) and digest(Path(__file__).resolve().with_name(name)) == h
    rows = {r['id']:r for r in seal['rows']}
    assert report['n'] == p['n'] == len(rows) == len(seal['rows']) == 500
    assert all(re.fullmatch('[A-Za-z0-9_-]+', i) for i in rows)
    assert rows.keys() == {f.stem for f in (folder/'scores').glob('*.json')}
    return p, lock, rows


def choice(old, extra, order):
    k = old['chosen']
    scores = old['scores']
    ref = scores[k]
    if ref['ok']:
        seen = {v['sha'] for v in scores.values()}
        poses = [j for j,v in sorted(extra.items()) if v['ok'] and (v['turn'] or v['source'] not in seen)
                 and v['reg'] >= ref['reg']-.015 and v['value'] > ref['value']+.010]
        if poses:
            return max(poses, key=lambda j:extra[j]['value']), 'pose'
        if k.startswith('neighbor'):
            keys = [j for j in sorted(scores) if j.startswith('neighbor') and scores[j]['ok']]
            assert all(order['valid'][j] == scores[j]['sha'] for j in keys)
            v = [order['fill'][j] for j in keys]
            if max(v)-min(v) >= .20:
                a,b = [max(keys, key=lambda j:order[m][int(j[-1])]) for m in ('matched','kernel')]
                if a == b and a != k:
                    return a, 'agreement'
    return k, 'original'


def check_blind(rows, new, assets):
    orders = read(NEW/'geometry/orders.json', assets[3])
    for i,r in rows.items():
        t = new[i]
        a = read(OLD/'blind'/(i+'.json'), r['blind_sha256'])
        b = read(NEW/'blind'/(i+'.json'), t['blind_sha256'])
        assert i == a['id'] == b['id'] and r['arm'] == a['chosen'] == b['before']
        assert a['variants'][r['arm']] == r['code'] and a['bind']['plan'] == assets[-1]
        assert b['bind'] == dict(inputs=assets, prior=r['blind_sha256'])
        assert choice(a,b['extra'],orders[i]) == (b['after'],b['method']) == (t['arm'],t['method'])
        code = t['code']
        assert b['sha'] == hashlib.sha256(code.encode()).hexdigest()
        if t['method'] == 'pose':
            h = b['extra'][t['arm']]['sha']
            if h != b['sha']:
                prefix, sep, tail = code.rpartition('\nresult = result.translate(')
                assert sep and re.fullmatch(r'\([-+0-9., eE]+\)\)',tail)
                assert hashlib.sha256(prefix.encode()).hexdigest() == h
        else:
            assert code == a['variants'][t['arm']]
    for key,h in read(NEW/'geometry/supplements.json', assets[4]).items():
        assert re.fullmatch('[0-9a-f]{64}',key)
        d = NEW/'geometry/supplement'/key
        result = read(d/'outcome.json',h)
        bind = read(d/'binding.json',result['binding'])
        assert result['fill'] == orders[bind['id']]['fill'][bind['key']]
        assert result['attempts'] == [digest(d/f'attempt_{j}.json') for j in range(5)]


def scores(folder, rows, impl):
    out = []
    for i,r in sorted(rows.items()):
        m = read(folder/'scores'/(i+'.json'))
        assert m['id'] == i and m['scoring_implementation'] == impl
        assert m['code_sha256'] == hashlib.sha256(r['code'].encode()).hexdigest()
        assert m['prompt_tokens'] == r['total_prompt_tokens'] and m['generated_tokens'] == r['total_completion_tokens']
        assert m['truncated'] == r['any_truncated'] and m['winner_truncated'] == bool(r['truncated'])
        assert m['valid_single'] in (0,1) and m['valid_any'] in (0,1) and m['valid_single'] <= m['valid_any']
        assert all(0 <= m[k] <= 1.000001 for k in IOU) and m.get('status') in (None,'scoring_timeout')
        assert m['scoring_timeout'] == (m.get('status') == 'scoring_timeout')
        assert not m['scoring_timeout'] or not any(m[k] for k in IOU)
        out.append(m)
    return out


def audit():
    state = read(NEW/'state.json')
    assert state['phase'] == 'completed' and re.fullmatch('[0-9a-f]{64}',state['summary'])
    report = read(NEW/'summary.json',state['summary'])
    assert report['status'] == 'completed' and report['n'] == 500 and report['reached_0p70'] is state['target']
    assert report['incumbent_summary'] == BANK_SHA and report['paired_metric'] == NORM
    assert (report['target'],report['seed'],report['resamples'],report['tie_tolerance']) == (.70,42,10000,1e-6)
    old = read(OLD/'summary.json', BANK_SHA)
    prior, bank, rows = evidence(OLD, old)
    p, lock, new = evidence(NEW, report)
    assert {'iter24_release.py','iter24_score.py','iter24_gate.py','iter86_replay.py'} <= p['scripts'].keys()
    assert all(p['scripts'][k] == h for k,h in prior['scripts'].items())
    assert p['incumbent_lock'] == digest(OLD/'prediction_lock.json') and p['incumbent_summary'] == BANK_SHA
    done = read(ROOT/'confirm512/finish/state.json')
    assert done['phase'] == 'completed' and done['qualified'] is True
    assert p['confirmation'] == report['confirmation'] == done['summary'] == digest(ROOT/'confirm512/score/report.json')
    assert rows.keys() == new.keys() and report['selection_counts'] == dict(Counter(t['arm'] for t in new.values()))
    assert all(p[k] == prior[k] for k in ('views','refs_sha256','source_protocol_sha256','old_seal_sha256','start_sha256','policy'))
    assets = lock['assets']
    assert assets == [report['protocol_sha256'], digest(NEW/'rotated/shortlist.json'),
                      digest(NEW/'rotated/admitted.json'), digest(NEW/'geometry/orders.json'),
                      digest(NEW/'geometry/supplements.json'), digest(OLD/'library_lock.json')]
    assert bank['library'] == assets[-1] and digest(NEW/'refs.jsonl') == p['refs_sha256']
    check_blind(rows,new,assets)
    impl = report['scoring_implementation']
    assert impl == old['scoring_implementation']
    a,b = scores(OLD,rows,impl),scores(NEW,new,impl)
    assert all(x['step_sha256'] == y['step_sha256'] for x,y in zip(a,b))
    import numpy as np
    draws = np.random.default_rng(42).integers(500,size=(10000,500))
    pair = report['vs_bank80']
    def verify(summary,items):
        x = np.array([m[NORM] for m in items],float)
        assert summary['n'] == len(items) and summary['reached_0p70'] is (mean(m[NORM] for m in items) >= .70)
        assert summary['valid_single_count'] == sum(m['valid_single'] for m in items)
        assert summary['scoring_timeout_count'] == sum(m['scoring_timeout'] for m in items)
        assert summary['at_least_0p70_count'] == (x>=.70).sum()
        for k in (*IOU,'valid_single','valid_any'):
            assert abs(summary[k]-mean(m[k] for m in items)) < 1e-10
        return x
    u,v = pair['bank80'],pair['candidate']
    x,y = verify(u,a),verify(v,b)
    assert u == old['all']['retrieval'] and v == report['all']['retrieval']
    assert v['reached_0p70'] == state['target']
    d,delta = y-x,pair['delta']
    for k in (*IOU,'valid_single','valid_any','gate_score'):
        assert abs(v[k]-u[k]-delta[k]) < 1e-10
    for r,z in ((u,x),(v,y),(delta,d)):
        ci = np.quantile(z[draws].mean(1),[.025,.975])
        assert np.allclose(r[NORM+'_ci95'],ci,rtol=0,atol=1e-10)
    assert [delta[k] for k in ('gain','tie','hurt')] == [(d>1e-6).sum(),(abs(d)<=1e-6).sum(),(d< -1e-6).sum()]
    strong = (x>=.78) & np.array([bool(m['valid_single']) for m in a])
    assert pair['GUARD'] == dict(pinned_mastered=int(strong.sum()),soft_hurt=int((strong & (d<-.08)).sum()))
    assert state == read(NEW/'state.json') and state['summary'] == digest(NEW/'summary.json')
    return dict(n=500,summary=state['summary'],protocol=assets[0],bank80=u[NORM],candidate=v[NORM],
                delta=delta[NORM],ci95=delta[NORM+'_ci95'],valid=v['valid_single_count'],target=state['target'])


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    try:
        result = audit()
    except Exception as error:
        tb = error.__traceback__
        while tb.tb_next and tb.tb_next.tb_frame.f_code.co_filename == __file__:
            tb = tb.tb_next
        raise SystemExit(f'Audit blocked: {type(error).__name__}, line {tb.tb_lineno}') from None
    print(json.dumps(result,allow_nan=False))

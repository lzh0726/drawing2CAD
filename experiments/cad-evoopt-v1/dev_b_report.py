"""Compare locked Dev-Evolve visual choices using frozen OCCT results, without regenerating."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np

root = Path(__file__).resolve().parent/'reports'/'stageB'


def load(name):
    return json.loads((root/name).read_bytes())


def contrast(d):
    rng = np.random.default_rng(42)
    lo,hi = np.quantile(rng.choice(d,(10000,len(d))).mean(1),[.025,.975])
    wins,losses = int(sum(d>1e-6)),int(sum(d< -1e-6))
    return f'{d.mean():+.5f} | [{lo:+.5f}, {hi:+.5f}] | {wins}/{losses}/{len(d)-wins-losses}'


def main():
    r = load('report_60.json')
    p = load('alternatives.json')
    assert r['seal_sha256']==p['seal_sha256'] and r['status']=='completed' and not r['unresolved']
    assert p['split']=='dev' and r['metric']=='iou_paper_normalized'
    cases = {x['id']:x for x in r['cases']}
    assert len(cases)==len(r['cases'])==len(p['rows'])==60
    assert set(cases)=={x['id'] for x in p['rows']}
    scores = defaultdict(list)
    budget = defaultdict(int)
    gaps = defaultdict(list)
    lost = []
    for row in sorted(p['rows'],key=lambda x:x['id']):
        c = cases[row['id']]
        events = {e['key']:e for e in c['events']}
        assert events.keys()==row['log'].keys()
        options = {'A':c['A'], **{k:e['iou'] for k,e in events.items()}}
        scores['A'].append(c['A'])
        scores['best'].append(max(options.values()))
        assert abs(scores['best'][-1]-c['oracle'])<1e-8
        for k,x in row['variants'].items():
            scores[k].append(options[x['key']])
            budget[k]+=x['tokens']
        assert row['variants']['b2r2']['key']==c['chosen'] and scores['b2r2'][-1]==c['B']
        if c['missed']<=1e-6: continue
        best=c['best']
        if best=='A':
            reason='先前的 A 答案更好'
        elif not events[best]['accepted']:
            reason='分支拒绝 ' + '+'.join(row['log'][best]['local'])
        elif not events[best]['global_eligible']:
            reason='后续替换' if row['log'][best]['global_gate']==[] else '未通过最终门槛或被后续替换'
        else:
            reason='最终排序落选'
        gaps[reason].append(c['missed'])
        lost.append((c['missed'],c['id'][:8],reason,c['A'],c['B'],c['oracle']))
    v={k:np.asarray(a) for k,a in scores.items()}
    assert abs(sum(sum(a) for a in gaps.values())/60-r['means']['missed'])<1e-6
    for stage,key in [('A','A'),('B','b2r2')]:
        g=load(f'stage{stage}_metrics.json')['groups']['dev']
        assert abs(v[key].mean()-g['iou_paper_normalized'])<1e-6
    names=[('A','保留 A'),('b1r1','仅第一分支，1 轮'),('b1r2','仅第一分支，2 轮'),
           ('b2r1','最多两分支，1 轮'),('b2r2','正式 B，最多两分支，2 轮'),
           ('all_global','跳过分支门槛，统一与 A 比较'),('rank_only','有效单实体直接按视觉分排序'),
           ('best','参考 STEP 事后择优上限')]
    lines=['# 开发集 60 题的视觉精修复核','',
           '用 A 已选答案和 B 全部实际修订回放。分支与轮数对照只使用相应前缀，未重新生成。其他排序对照也只复用实际轨迹，后一次生成仍依赖原决策。每题按冻结 OCCT 的 Norm IoU 计分。','',
           '| 选法 | 平均 IoU | 相对 A | 配对 95% 区间 | 升/降/平 | 额外生成 token/题 |',
           '|---|---:|---:|---:|---:|---:|']
    for k,name in names:
        tok=budget[k if k!='best' else 'b2r2']/60
        lines.append(f'| {name} | {v[k].mean():.5f} | {contrast(v[k]-v["A"])} | {tok:,.0f} |')
    lines+=['','| 正式 B 增加的步骤 | 平均增量 | 配对 95% 区间 | 升/降/平 | 多用 token/题 |',
            '|---|---:|---:|---:|---:|']
    for k,name in [('b1r2','第二条分支'),('b2r1','第二轮精修')]:
        lines.append(f'| {name} | {contrast(v["b2r2"]-v[k])} | {(budget["b2r2"]-budget[k])/60:,.0f} |')
    lines+=['','## 正式结果与事后择优的差距','',
            '每题只归到最高 IoU 答案的一个去向。J 代表视觉综合分增益未超过 0.003，sil 代表轮廓保护未通过，view 代表至少一个视角下降达到 0.05。','',
            '| 最佳答案去向 | 题数 | 对 60 题均值的损失 |','|---|---:|---:|']
    for reason,arr in sorted(gaps.items(),key=lambda x:-sum(x[1])):
        lines.append(f'| {reason} | {len(arr)} | {sum(arr)/60:.5f} |')
    lines+=['', '| 开发题前缀 | A | B | 事后最高 | 原因 |','|---|---:|---:|---:|---|']
    for _,sid,why,a,b,best in sorted(lost,reverse=True)[:6]:
        lines.append(f'| {sid} | {a:.5f} | {b:.5f} | {best:.5f} | {why} |')
    lines+=['','区间按题配对自助抽样 10,000 次，种子 42，判平阈值 1e-6。事后上限使用参考 STEP，仅用于定位损失，未用于运行时选答案。全部分析只限开发集。']
    (root/'StageB_精修收益与漏选分析.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()


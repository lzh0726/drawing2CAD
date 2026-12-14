"""从开发集预算记录生成 Stage C 几何收益报告。"""
import json
import math
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent/'reports/stageC'
STAGES=('B','coarse','ten','C')
EPS=1e-6


def validate(data):
    rows=data['cases']
    if not (data['status']=='completed' and data['split']=='dev' and data['n']==len(rows)==60
            and all(isinstance(r['id'],str) and r['id'].strip() for r in rows)
            and len({r['id'] for r in rows})==60):
        raise ValueError('需要已完成的开发集 60 道唯一题目')
    for r in rows:
        n,t,c,a=r['n_params'],r['n_touched'],r['counts'],r['accepted']
        y=[r[k] for k in STAGES]
        peak,j=r['peak'],r['j_gain']
        if not (len(c)==len(a)==3 and all(type(v) is int and v>=0 for v in [n,t,*c,*a])
                and t<=min(n,sum(c)) and c[0]<=18 and sum(c[:2])<=25 and sum(c)<=32
                and all(x<=z for x,z in zip(a,c))
                and all(type(v) in (int,float) and math.isfinite(v) for v in [*y,peak,j])
                and 0<=min(y)<=max(y)<=peak<=1
                and all(a[i] or abs(y[i+1]-y[i])<=EPS for i in range(3))):
            raise ValueError('探测预算或指标无效 '+r['id'])
    return sorted(rows,key=lambda r:r['id'])


def render(data):
    rows=validate(data)
    y=np.array([[r[k] for k in STAGES] for r in rows])
    counts=np.array([r['counts'] for r in rows])
    accepts=np.array([r['accepted'] for r in rows])
    draws=np.random.default_rng(42).integers(0,60,size=(10000,60))
    out=['# Stage C 搜索预算与几何收益','',
         '开发集 60 题，几何指标均为冻结 OCCT 的 Norm IoU。粗扫最多取 3 个参数，每个参数试 6 档。','',
         '| 阶段 | 终点均值 | 平均增量 | 增量 95% 区间 | 升 | 降 | 平 | 每题新增探测 | 接受总次 |',
         '|---|---|---|---|---|---|---|---|---|',
         f'| B 起点 | {y[:,0].mean():.5f} | — | — | — | — | — | — | — |']
    for name,i,k in [('B → 粗扫',0,1),('粗扫 → ±10%',1,2),('±10% → ±4%（C）',2,3),('B → C 合计',0,3)]:
        d=y[:,k]-y[:,i]
        lo,hi=np.quantile(d[draws].mean(1),[.025,.975])
        out.append(f'| {name} | {y[:,k].mean():.5f} | {d.mean():+.5f} | [{lo:+.5f}, {hi:+.5f}] '
                   f'| {(d>EPS).sum()} | {(d< -EPS).sum()} | {(abs(d)<=EPS).sum()} '
                   f'| {counts[:,i:k].sum()/60:.2f} | {accepts[:,i:k].sum()} |')
    n,t=np.array([(r['n_params'],r['n_touched']) for r in rows]).T
    use=n>0
    coverage=(f'有可调参数的 {use.sum()} 题平均覆盖率为 {(t[use]/n[use]).mean():.2%}。'
              if use.any() else '全部题目均无可调参数，平均覆盖率无定义。')
    losses=sum(r['j_gain']>EPS and r['C']-r['B']< -EPS for r in rows)
    peak=np.mean([r['peak'] for r in rows])
    out+=['','按题目 ID 排序，使用 NumPy 随机种子 42 做 10000 次按题配对自助抽样，取均值差的 2.5% 和 97.5% 分位数。绝对差不超过 1e-6 记平。','',
          f'{coverage}实际触及 {t.sum()} 个参数，共 {n.sum()} 个，未触及 {n.sum()-t.sum()} 个。','',
          f'从 B 到 C，视觉综合分上升但几何指标下降的有 {losses} 题。','',
          f'逐题峰值均值为 {peak:.5f}，比 C 高 {peak-y[:,3].mean():.5f}。峰值仅取 B 与所有已接受中间状态的几何最大值，属于事后上限，不能作为正式成绩。']
    delta=y[:,3]-y[:,0]
    tail=y[:,3]-y[:,1]
    lo,hi=np.quantile(tail[draws].mean(1),[.025,.975])
    order=np.argsort(delta)
    out+=['','## 增益集中度','',
          f'粗扫之后两轮合计新增 {counts[:,1:].sum()} 次探测，均值增加 {tail.mean():+.5f}，95% 区间为 [{lo:+.5f}, {hi:+.5f}]。'
          f'其中 {(tail>EPS).sum()} 题改善、{(tail< -EPS).sum()} 题下降、{(abs(tail)<=EPS).sum()} 题持平。','',
          f'仅作敏感性检查，去掉增益最大的三题后，剩余 57 题从 B 到 C 的平均增量为 {delta[order[:-3]].mean():+.5f}。'
          f'同时去掉最大三次增益和最大三次损失后，剩余 54 题的增量为 {delta[order[3:-3]].mean():+.5f}。正式均值保留全部 60 题。','',
          '| 开发题前缀 | B 起点 | 粗扫后 | ±10% 后 | C 最终 | 净变化 |',
          '|---|---:|---:|---:|---:|---:|']
    for i in [*order[-3:][::-1],*order[:3]]:
        out.append(f'| {rows[i]["id"][:8]} | '+' | '.join(f'{v:.5f}' for v in y[i])+f' | {delta[i]:+.5f} |')
    return '\n'.join(out)+'\n'


if __name__=='__main__':
    report=render(json.loads((ROOT/'dev_c_budget.json').read_bytes()))
    (ROOT/'StageC_搜索预算与几何收益.md').write_text(report,encoding='utf-8')

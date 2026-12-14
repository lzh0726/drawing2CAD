"""比较 Stage C 在同一开发集、同一探测预算下的两种搜索顺序。"""
import json
from pathlib import Path
import re

import numpy as np
from dev_c_report import EPS, validate

ROOT=Path(__file__).resolve().parent/'reports/stageC'


def align(budget,scores):
    base=validate(budget)
    seal=budget['seal_sha256']
    rows=scores['cases']
    index={r['id']:r for r in rows}
    if not (re.fullmatch('[0-9a-f]{64}',seal) and scores['seal_sha256']==seal
            and scores['status']=='completed' and scores['split']=='dev'
            and len(rows)==len(index)==37 and set(index)=={r['id'] for r in base if r['n_params']>4}
            and all(type(r['pilot']) is bool and type(r['changed']) is bool for r in rows)
            and sum(r['pilot'] for r in rows)==11):
        raise ValueError('封存哈希、开发集题目或先导试验分组不一致')
    pairs=[]
    for b in base:
        n=b['n_params']
        s=index.get(b['id'])
        if s and not (type(s['n_params']) is int and s['n_params']==n<=8
                      and type(s['trials']) is int and s['trials']==sum(b['counts'])==32
                      and type(s['balanced']) in (int,float) and 0<=s['balanced']<=1):
            raise ValueError('参数数目、探测预算或几何指标不一致 '+b['id'])
        pairs.append((s['pilot'] if s else None,b['C'],s['balanced'] if s else b['C'],
                      n,b['n_touched'],n if s else b['n_touched']))
    return pairs


def summary(name,group):
    old,new,n,t,u=np.asarray([x[1:] for x in group],float).T
    d=new-old
    means=np.random.default_rng(42).choice(d,(10000,len(d))).mean(1)
    lo,hi=np.quantile(means,[.025,.975])
    use=n>0
    coverage=[(a[use]/n[use]).mean() for a in (t,u)]
    return (f'| {name} | {len(d)} | {old.mean():.5f} | {new.mean():.5f} | {d.mean():+.5f} '
            f'| [{lo:+.5f}, {hi:+.5f}] | {(d>EPS).sum()} | {(d< -EPS).sum()} | {(abs(d)<=EPS).sum()} '
            f'| {coverage[0]:.2%} | {coverage[1]:.2%} |')


def render(budget,scores):
    pairs=align(budget,scores)
    eligible=[x for x in pairs if x[0] is not None]
    out=['# Stage C 均衡搜索对照','',
         '主对照从 37 道参数超过 4 个的开发题中剔除 11 道先导试验题，保留其余 26 题。两种方法每题各探测 32 次。','',
         '几何指标采用冻结 OCCT 计算的 Norm IoU，增量为均衡 C 减去原 C。','',
         '| 样本 | 题数 | 原 C | 均衡 C | 平均增量 | 增量 95% 区间 | 升 | 降 | 平 | 原覆盖率 | 均衡覆盖率 |',
         '|---|---|---|---|---|---|---|---|---|---|---|',
         summary('主对照',[x for x in eligible if not x[0]]),
         summary('先导试验',[x for x in eligible if x[0]]),
         summary('全部重跑题',eligible),summary('开发集整体',pairs),'',
         '开发集整体另含 23 道参数不超过 4 个的题。这些题直接沿用原 C 的结果和覆盖率，配对差均为零。','',
         '原 C 按参数顺序细调。均衡 C 保留前三个参数的粗扫，优先对其余参数试探 ±10%，再按已接受的视觉分增益分配 ±4% 细调。','',
         '覆盖率按题计算触及参数数目占可调参数数目的比例，再对有参数的题取平均。原 C 采用实测记录。均衡 C 在重跑题中预期全覆盖，回放程序逐题核实了探测记录。','',
         '每组按题目 ID 排序，使用 NumPy 随机种子 42 做 10000 次按题配对自助抽样，取均值差的 2.5% 和 97.5% 分位数。绝对差不超过 1e-6 记平。','',
         '含先导试验题的汇总仅供开发集分析。']
    return '\n'.join(out)+'\n'


if __name__=='__main__':
    result=render(*(json.loads((ROOT/name).read_bytes()) for name in ('dev_c_budget.json','coverage_scores.json')))
    (ROOT/'StageC_均衡搜索对照.md').write_text(result,encoding='utf-8')

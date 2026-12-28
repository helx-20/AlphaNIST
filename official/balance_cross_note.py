"""Describe the original-target error, separate from the predeclared within-D decision."""
import json
import sys
from pathlib import Path
import math
import numpy as np

from balance_cross_stats import run,NAMES,EDGES,SEED


def fmt(x):
    return '{point:+.3f} [{lo:+.3f}, {hi:+.3f}]'.format(**x)


def display(d):
    rows=d['items']
    assert len(rows)==30 and d['n']==[96,96] and d['seed']==SEED and d['draws']==10000
    for v in rows.values():
        assert v['se']>0 and math.isfinite(v['point'])
        assert math.isclose(v['hi']-v['point'],v['se']*d['critical'],abs_tol=1e-10)
        assert math.isclose(v['point']-v['lo'],v['se']*d['critical'],abs_tol=1e-10)
    print('# 加份与平衡合起来，和原训练库相比如何\n')
    print('原训练库按原序取一批记为 P，平衡分组记为 B。给历史上既有成功又有失败的初态增加份额后，同样两种取法记为 D 和 DB。'
          '四种取法冻结同一第 84,000 轮模型。这里的常规组也从四段候选中等概率取完整一段。'
          '比较针对一次取样的梯度，没有做优化器更新。\n')
    main=rows['sweep_DB_P_mse']
    print(f'**相对 P，DB 的整段梯度方差变化为 {fmt(rows["sweep_DB_P_variance"])}%，加上平均梯度偏移平方后的均方误差变化为 {fmt(main)}%。** '
          '同一份额下的降幅与跨训练库的降幅不能直接相加。后者会受初态分布改变的影响。\n')
    print('以下各项先除以右侧方法的总方差，再乘 100。括号为 95% 同时区间。负变化表示降低。异池乘积给出的平方估计可为负。\n')
    print('| 规模 | 比较 | 方差变化 | 平均梯度偏移平方 | 含偏移的误差变化 |')
    print('|---|---|---:|---:|---:|')
    show=list(zip(NAMES,('整段','首小批'),strict=True))
    for level,title in show:
        for k,_,_ in EDGES:
            row=[rows[f'{level}_{k}_{m}'] for m in ('variance','shift2','mse')]
            assert abs(row[0]['point']+row[1]['point']-row[2]['point'])<1e-9
            print('|',title,'|',k.replace('_',' 对 '),'|',' | '.join(map(fmt,row)),'|')
    print('\n## 平均梯度沿原方向变了多少\n')
    print('以右侧方法的平均梯度作方向。沿原方向的倍率等于两组均值内积除以右侧均值的模长平方，1 表示该方向分量相同。'
          '倍率只在右侧信号区间下端为正时给点估计。前两列仍以右侧的总方差作分母，最后一列无量纲。\n')
    print('| 规模 | 比较 | 原均值的模长平方 | 两组均值内积减原均值模长平方 | 投影倍率 |')
    print('|---|---|---:|---:|---:|')
    for level,title in show:
        for k,_,_ in EDGES:
            p,b=[rows[f'{level}_{k}_{m}'] for m in ('signal','along')]
            q=f"{1+b['point']/p['point']:.3f}" if p['lo']>0 else '—'
            print('|',title,'|',k.replace('_',' 对 '),'|',fmt(p),'|',fmt(b),'|',q,'|')
    print(f'\n原库与加份库各取 96 个独立双卡池。各池四组均值跨库取全体 9,216 种内积，分别在两库内整池留一。'
          f'10,000 次高斯乘子同时覆盖 30 项，种子 {SEED}，临界倍数 {d["critical"]:.6f}。'
          '均值接近时偏移平方的一阶区间可能不准。即使偏移相对总方差很小，也需要看它与平均梯度的大小关系。'
          '方向投影不能排除正交分量变化，以上结果不能推出策略成功率变化。')
    print('\n[补充方案](BALANCE_CROSS_CN.md) · [原库](balanceGram97formal.json) · [加份库](jointGram97formal.json) · '
          '[跨库内积](crossGram97.json) · [逐项区间](crossStats97.json)')


if __name__=='__main__':
    root=Path(sys.argv[1])
    data=json.loads((root/'crossStats97.json').read_bytes())
    assert data==run(root)
    display(data)

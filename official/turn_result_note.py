"""Readable signed updates. No off-policy training counterfactual."""
import numpy as np
import sys,json
from pathlib import Path
from turn_result import COLS,main

NAMES=('起点动量','熵','起点策略项','概率比与得分变化','正优势截断','负优势截断','两类截断合计','其中均值平移的影响','实际位移')


def cell(row):
    m,_,l,h=[x*1.e6 for x in row]
    return f'{m:+.2f} [{l:+.2f}, {h:+.2f}]'


def report(d):
    tab=d['tab']
    both=('W','R','W-R')
    a=tab['W']['summary']
    b=tab['R']['summary']
    print('# 第四关节的噪声在哪一步开始变小')
    print()
    print(f"从 84 千轮同一模型出发，24 个新池中，优先挑片段的 W 有 {tab['W']['negative']} 池在一轮后缩小第四关节标准差，随机选取的 R 有 {tab['R']['negative']} 池缩小。两组的平均变化分别为 {a['actual'][0]:+.7f}、{b['actual'][0]:+.7f}。")
    print()
    print('## 一轮实际位移如何组成')
    print()
    print('所有数字均以百万分之一为单位，正号表示增大噪声。前六行与最后一行之间的微小差距是数值残差。两类截断合计和其中均值平移的影响属于分项说明，不重复相加。')
    print()
    print('| 第四关节 | 优先选 W | 随机选 R | W−R |')
    print('|---|---:|---:|---:|')
    for code,name in zip(COLS,NAMES,strict=True):
        print(f'| {name} | '+' | '.join(cell(tab[k]['summary'][code]) for k in both)+' |')
    print()
    print('起点策略项按原动作分布计算。概率比与得分变化是参数移动后、不截断时的增量。正、负优势截断分别对应概率比越过上界、下界时去掉的更新。每一项都经过当步实际梯度限幅和 Adam 的加权。')
    print()
    print(f"重算入选优势均值相对沿用全池均值，给 W 的标准化优势平均增加 {d['diag']['W']['shift']['average']:+.5f}，R 为 {d['diag']['R']['shift']['average']:+.5f}。表中平移项只比较同一路径上计入与扣除该常数后的两类截断差，允许优势变号。不包含平移对未截断梯度的影响。")
    print()
    print('## 每走完一遍入选数据，标准差累计变了多少')
    print()
    print('| 已走小批数 | W 累计位移 | R 累计位移 | 差额 | W 截断累计 | R 截断累计 |')
    print('|---:|---:|---:|---:|---:|---:|')
    paths=[np.array(tab[k]['path']).cumsum(0)*1.e6 for k in both]
    for n in (1,2,3,4,8,12,16,20):
        ys=[x[n-1,7] for x in paths]+[x[n-1,4:6].sum() for x in paths[:2]]
        print(f'| {n} | '+' | '.join(f'{x:+.2f}' for x in ys)+' |')
    print()
    print('同一份数据重复五遍，每遍四个小批。表中每行都是截至该步的累计变化。')
    print()
    print('## 一轮后八个动作维度的实际位移')
    print()
    print('| 维度 | W | R | W−R |')
    print('|---:|---:|---:|---:|')
    for j in range(8):
        print(f'| {j+1} | '+' | '.join(f"{tab[k]['net'][7][j]*1e6:+.2f}" for k in both)+' |')
    print()
    print('## 核对和限制')
    print()
    peak=max(tab[k]['peak'] for k in both[:2])*1.e6
    print(f"短测 2 池与正式 24 池分开。短测另做不带记录器的重放核对。正式每个池每组按两次打乱取平均。第四关节每个小批的平均重建误差绝对值最大为 {peak:.4f} 个百万分之一。")
    print()
    print(f"同池配对，第四关节 27 个均值给出 95% 同时区间，10,000 组高斯乘子，种子 {d['seed']}，临界值 {d['critical']:.5f}。其余维度和路径仅作描述。")
    print()
    print('这些项能重建原更新，不能当成去掉某一项之后的训练效果。更换一项会连带改变后续概率比、学习率和动量。一次更新也不能说明长期成功率。')


if __name__=='__main__':
    root=Path(sys.argv[1])
    data=json.loads((root/'turnResults118.json').read_bytes())
    v=main(root)
    assert abs(data['critical']-v['critical'])<1e-10 and data['source']==v['source']
    for key in data['tab']:
        for name in COLS:
            np.testing.assert_allclose(data['tab'][key]['summary'][name],v['tab'][key]['summary'][name],atol=1.e-11)
    report(data)

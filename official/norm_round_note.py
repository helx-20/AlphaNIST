"""Report predeclared dispersion contrasts without substituting them for policy evaluation."""
from pathlib import Path
import json,sys
import numpy as np
from bridge_note import table,row
from norm_round_stats import CONTRASTS,FIELDS,METHODS,SEED,N,DRAWS

LABEL={'n':'二范数','p':'原打乱','u':'均匀有放回'}
BETA={'z':'0','d':'0.0024','o':'0.006'}


def interval(x,c=1.,places=3):
    a,b=x['interval']
    return f"{x['value']*c:.{places}f} [{a*c:.{places}f}, {b*c:.{places}f}]"


def show(z):
    assert z['n']==N and z['steps']==37748736 and z['methods']==list(METHODS)
    assert (z['seed'],z['draws'])==(SEED,DRAWS)
    results=z['results']
    assert set(results)=={METHODS[i]+'-'+METHODS[j] for i,j in CONTRASTS}
    ratios=results['nd-pd']
    def change(k):
        x=ratios[k]['value']-1.
        return ('下降' if x<0 else '上升')+f'{abs(x):.1%}'
    def verdict(k):
        lo,hi=ratios[k]['interval']
        return '区间整体低于 1' if hi<1. else ('区间整体高于 1' if lo>1. else '区间包含 1')
    print('# 从第一个小批到第 20 次更新，二范数重采样能降低多少方差？\n')
    print(f"以熵系数 0.0024 为例，和原打乱相比，按二范数抽样并补权后，首小批策略梯度总方差{change('first')}，20 次更新后策略参数位移的总方差{change('total')}（{verdict('total')}）。算上平均位移的变化，均方误差比为 **{interval(ratios['mse'])}**。\n")
    print('在同一份 113,000 轮模型上，先用 0.4 倍动作标准差采 48 组独立数据。每组用两卡各 4,096 道采 96 步，取最后的 32 步。三种取数和三档熵共用这份数据。每次都从相同的模型、观测统计和 Adam 状态出发，做完 20 次更新就复原。这里没有追加长训，也没有用五库挑设置。\n')
    print('## 换一种取数方式，梯度与更新如何变化\n')
    print('前三项为前者除以后者，小于 1 表示波动较小。均方误差把两种方法平均位移的差平方加到前者方差里，仍除以后者方差。末项是第四维对数标准差变化的差，乘一百万。正数表示前者更倾向增噪。方括号为 36 项同时 95% 区间。\n')
    table('熵系数','比较','首批梯度方差比','位移方差比','均方误差比','第四维变化差')
    for i,j in CONTRASTS:
        a,b=METHODS[i],METHODS[j]
        r=results[a+'-'+b]
        row(BETA[a[1]],LABEL[a[0]]+' 对 '+LABEL[b[0]],*[interval(r[k]) for k in FIELDS[:3]],
            interval(r['sigma'],1.e6,1))
    print('\n原打乱组把同一随机排列切成四份，按这个顺序一共用五遍。均匀有放回组每批重新等概率抽。二范数组在每次更新前，按当前参数重新计算每行策略梯度的二范数，混入一成均匀概率后独立抽取，以实际概率补权。和均匀有放回比，能把改变抽样概率与允许重复使用同一行的影响分开。\n')
    print('## 波动来自抽样还是换了一池数据？\n')
    print('换一池数据时，开局和仿真轨迹都变。对同一池重新取数时，只有小批内容或顺序变。分项都除以相同熵系数下原打乱的相应总方差。抽样项与换池项相加得到该组的总方差比。有限数据下，换池项的估计可能略小于零。\n')
    table('熵系数','方法','梯度抽样','梯度换池','位移抽样','位移换池')
    for i,m in enumerate(METHODS):
        row(BETA[m[1]],LABEL[m[0]],*[f"{z[k][j][i]/z['total'][j][i//3*3]:.4f}" for j in (0,1) for k in ('order','between')])
    print('\n## 第四维在一轮内的实际变化\n')
    print('下表按每次更新平均，单位仍是对数标准差乘一百万。最后一列是 20 次的合计。Adam 会延续先前的动量，参数当次的变化不能全部归给当前梯度。\n')
    table('熵系数','方法','第 1 次','第 2–5 次','第 6–10 次','第 11–15 次','第 16–20 次','合计')
    for m,line in zip(METHODS,z['paths'],strict=True):
        a=1.e6*np.array(line)
        row(BETA[m[1]],LABEL[m[0]],*[f'{a[l:h].mean():+.2f}' for l,h in ((0,1),(1,5),(5,10),(10,15),(15,20))],f'{a.sum():+.1f}')
    print('\n## 核验和解释范围\n')
    print(f"共采 37,748,736 个仿真步。每组数据对每种方法做两次独立取数，不把这两次当成独立训练样本。抽样方差用两次结果的差向量模长平方的一半估计。总体均值的模长平方和两方法均值之差的模长平方，只用不同数据组之间的向量内积估计。\n")
    print(f"用 48 组逐组留一估计标准误，10,000 次配对正态乘子给出同时区间，临界倍数 {z['critical']:.5f}。首小批策略梯度在两卡归并后、梯度裁剪前记录，位移只统计可训练的策略参数，包含学习率调整、梯度裁剪与 Adam 的实际影响。观测统计按原流程更新，单独核对。")
    print(f"\n首轮抽查的旧动作对数概率最大误差为 {z['peak_errors'][0]:.3g}，更新前概率比偏离 1 最多 {z['peak_errors'][1]:.3g}，重建动作最大误差为 {z['peak_errors'][2]:.3g}。")
    print('\n在参数和数据固定时，有放回抽样的补权保证梯度期望等于全池平均。它没有要求后面每次更新的参数相等。要判断成功率，仍看同轮的原版五库结果。')


if __name__=='__main__':
    show(json.loads((Path(sys.argv[1])/'normRoundResults143.json').read_bytes()))

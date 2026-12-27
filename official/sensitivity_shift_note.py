"""Generate the offline results from the checked independent training batches."""
import json,sys
from pathlib import Path
from sensitivity_shift_stats import build
from sensitivity_shift import AMOUNTS,POLICY,DESIGN
from sensitivity_read import digest


def main(w):
    a=json.loads((w/'sensitivityShift88.json').read_bytes())
    assert digest(w/'SENSITIVITY_SHIFT_CN.md')==DESIGN and a['mass_ok'] and a['valid']==28
    ref=build(w)
    assert a==ref
    def ci(k,j,n=4):
        v=a['terms'][k][j]
        return ('{:+.'+str(n)+'f} [{:+.'+str(n)+'f}, {:+.'+str(n)+'f}]').format(
            *(100*v[t] for t in ('estimate','lo','hi')))
    machines=('八卡机留出','原机复核')
    print('# 同一批开局上，动作头给出的方向能否增加成功率？')
    print()
    effect=[a['terms'][p]['improvement_2']['estimate']*100 for p in POLICY]
    print(f'**在 72,000 轮模型的训练开局分布上，顺着预测方向调整均值，两批的成功率分别估计提高 {effect[0]:.3f} 和 {effect[1]:.3f} 个百分点。** 反向调整则降低。两批各 524,288 局，沿用原策略的单条轨迹，按整局动作概率比换算，噪声标准差保持不变。这里没有评测新策略。[五库实测](STEER_CN.md)另列。')
    print()
    print('## 离线估计')
    print()
    print('每步先把方向向量的长度限制到 1/8，再把整局平方和限制在 1/4，最后乘以下表的倍数。单位是各维原动作标准差。未事后删局或截权。训练开局分布为 q，每局至多 350 步。成功率差以 (1−W)×失败指示量估计，W 是整局的概率比。按[分析方案](SENSITIVITY_SHIFT_CN.md)在各机器内按双卡批重抽 10,000 次，种子 8802。全表 28 项共用 95% 同时区间，临界倍数 '+format(a['critical'],'.6f')+'。区间只反映固定模型的抽样波动。')
    print()
    print('| 倍数 | 八卡机留出，百分点 | 原机复核，百分点 |')
    print('|---:|---:|---:|')
    for n in AMOUNTS:
        print('|',f'{n:+}','|',' | '.join(ci(k,f'improvement_{n}') for k in POLICY),'|')
    print()
    print('## 动作头捕获的预测信息')
    print()
    print('每组的预测改善为逐步平方误差减少量，累加到整局后除以成败方差。方向导数是该参数在零点变化一个单位时的局部成功率变化率，单位为百分点，未乘 64 或上表倍数。导数的尺度取决于方向定义，不能直接当成一次有限修改的收益。')
    print()
    print('| 分量 | 统计量 | 八卡机留出 | 原机复核 |')
    print('|---|---|---:|---:|')
    for j,name in enumerate(('均值','各维尺度','维间交叉')):
        for key,label,d in [('component','方差占比，%',4),('direction','方向导数',6)]:
            m=key+'_'+('mean','scale','cross')[j]
            print('|',name,'|',label,'|',' | '.join(ci(k,m,d) for k in POLICY),'|')
    print()
    x,y=[100*a['detail'][k]['interaction'] for k in POLICY]
    print(f'三项改善加起来还需计入样本交叉项，两批分别为 {x:+.6f}%、{y:+.6f}%，核回[完整动作头](SENSITIVITY_RESULT_CN.md)。逐维平方项贡献最大。这没有确定调整噪声尺度的有限步收益。')
    print()
    print('## 概率比检查')
    print()
    print('W 的总体均值应为 1。两批各四档的偏离区间都包含 0。表中有效比例为样本均值的平方除以样本二阶矩，末列是权重最大的十个失败占全部加权失败的比例。')
    print()
    print('| 留出 | 倍数 | 均值减 1，% | 二阶矩 | 有效比例 | 最大 W | 前十失败 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for k,name in zip(POLICY,machines,strict=True):
        for v in a['detail'][k]['tails']:
            n=v['amount']
            r=ci(k,f'mass_{n}',3)
            print(f"| {name} | {n:+} | {r} | {v['second']:.4f} | {v['ess']:.2%} | {v['maximum']:.2f} | {v['tail']:.2%} |")
    print()
    for k,name in zip(POLICY,machines,strict=True):
        v=a['detail'][k]
        print(f"{name}每局平均使用平方预算 {v['used']:.5f}，触顶 {v['saturated']:.2%}。")
        print()
    print('可查阅[八卡机逐卡汇总](sensitivityShiftHold88.json)、[原机逐卡汇总](sensitivityShiftCheck88.json)、[联合重抽](sensitivityShift88.json)、[逐局计算](sensitivity_shift.py)和[统计程序](sensitivity_shift_stats.py)。')


if __name__=='__main__':
    main(Path(sys.argv[1]))

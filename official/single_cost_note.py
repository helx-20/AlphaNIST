"""Describe the one-event conditional estimator without extrapolating to PPO."""
from pathlib import Path
import json,sys

TITLES={'current':'原排序，二分和四分混合','weighted':'加权排序，只二分'}
TASKS=('大齿轮','16 毫米插销','12 毫米插销','8 毫米插杆','RJ45')
BANDS=('低于 0.5','0.5 至不足 1.0','1.0 至不足 1.5','至少 1.5')


def span(s):
    return '['+', '.join(f'{x:+,.0f}' for x in s)+']'


def metric(x):
    return '—' if x is None else f'{x:+,.1f}'


def row(k,r):
    print(f"| {k} | {r['copies']:,} | {r['gain']:,.0f} | {r['cost']:,.0f} | {r['net']:+,.0f} | {span(r['interval'])} | {metric(r['per_copy'])} | {r['positive']}/{r['blocks']} |")


def table(items):
    print('| 范围 | 总副本数 | 源道收益 | 让位成本 | 每批净收益 | 95% 区间 | 每份副本净收益 | 净正批数 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for k,r in items:
        row(k,r)
    print()


def note(d):
    assert d['pilot'] is False and d['matched_reset_workers']==128
    r=d['marginal']
    print('# 一次分裂的梯度方差收支\n')
    print('下表中，正数表示线性梯度和的估计方差变小。源道收益是对同一状态多走一路能省下的方差，成本是随机删掉另外一局带来的额外方差。**不计进入新局后的梯度，也不计整段标准化。因此这些数值不能与整批 PPO 的百分比相加，不能代替连续训练的成功率。**\n')
    print('单位是未归一化策略梯度向量的范数平方。除副本总数、每份副本净收益和净正批数外，表中点估计都是双卡单批的均值。正负全按原值判断，展示时再取整。\n')
    print('## 两种规则\n')
    table([(label,r[k]['all']['all']) for k,label in TITLES.items()])
    z=d['weighted_minus_current']
    print(f"加权排序只二分减原规则，每批净收益差为 {z['mean']:+,.0f}，配对区间 {span(z['interval'])}。两者改变了选择源道、分裂份数和让位排名，且每批增加的副本数不同。\n")
    print('## 距离采样段末尾还有几步\n')
    for m,label in TITLES.items():
        print('### '+label+'\n')
        table([(f'{32-t} 步',r[m]['all'][str(t)]) for t in range(0,32,8)])
    print('## 原规则中四分相对二分的额外收益\n')
    print('同一批四分源道，先把四路的样本方差迹乘 1/2，扣掉第一组让位成本。再把样本方差迹乘 1/4，扣第二和第三组让位成本。两项加在一起等于四分相对不分的净收益。原先二分的源道是另一批状态，单独列出。\n')
    table([(label,r['current'][k]['all']) for k,label in [('two','原先二分'),('four','原先四分'),('first','其中从一路到两路'),('extra','其中从两路到四路')]])
    print('## 按源道任务和权重拆开\n')
    print('任务按源道归属，成本仍包括跨任务让位。权重用分裂前的开局校正权重。按同一条轨迹分组只作描述，同一次观察也不能用于确认从中选出的新分裂规则。\n')
    for m,label in TITLES.items():
        print('### '+label+'\n')
        table([(name,r[m]['task'+str(j)]['all']) for j,name in enumerate(TASKS)])
        table([(name,r[m]['w'+str(j)]['all']) for j,name in enumerate(BANDS)])
    err=max(v['error'] for v in d['raw'].values())
    print('## 检验条件\n')
    print(f"两卡各 4,096 道，352 步不分裂预跑，随后 32 步只在一个时点分配。共 64 个重置批次，每个时点 16 批。128 对逐卡首帧、重置序列起点和动作随机状态均核对一致。到分配时仍逐道占用完全相同初态槽的有 {d['matched_slots_workers']} 对。槽号不保证当前物理状态相同。抽查梯度相对直接求导的最大误差为 {err:.3g}。\n")
    print('各项区间按时点分层，对完整双卡批次配对重抽 10,000 次，报告逐项 95% 基本区间，未做多重校正。只有 16 批的时点估计对极端样本敏感。梯度实际效果以[连续分裂的冻结测试](FREEZE_RESULT_CN.md)为准。\n')
    print('[事先约定和公式](SINGLE_CN.md) · [汇总与核对摘要](single76formal.json) · [核算脚本](single_report.py) · [验证](test_single_report.py)')


if __name__=='__main__':
    note(json.loads((Path(sys.argv[1])/'single76formal.json').read_bytes()))

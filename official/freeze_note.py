"""Render only predeclared contrasts and descriptive diagnostics."""
import json
import sys
from pathlib import Path

NAMES={'control':'不分裂','current':'原二分及四分','binary':'原排序只二分','weighted':'加权排序只二分'}


def show(d):
    z=d['comparison']
    v=d['with_entropy']['variance']
    assert d['pilot'] is False and z['n']==64 and len(z['rows'])==6
    assert z['reps']==10000 and d['coordinates']==1749136
    assert abs(v-d['without_entropy']['variance'])<v*1.e-9
    scale=100./v
    pct=lambda v:f'{v*scale:+.2f}'
    rng=lambda i:'['+', '.join(pct(x) for x in i)+']'
    table=[]
    neg=[]
    pos=[]
    for m in ['current','binary','weighted']:
        for pref,descr in [('native','原样'),('retained','校正')]:
            r=z['rows'][m+'_'+pref]
            assert r['n']==64 and abs(r['control']-v)<v*1.e-9
            assert abs(r['delta']-(r['candidate']-r['control']+r['shift']))<v*1.e-10
            lbl=NAMES[m]+'，'+descr
            lo,hi=r['simultaneous']
            if lo>0:
                pos.append(lbl)
            if hi<0:
                neg.append(lbl)
            table.append(f"| {NAMES[m]} | {descr} | {pct(r['candidate']-v)} | {r['shift']*scale:+.4f} | {pct(r['delta'])} | {rng(r['interval'])} | {rng(r['simultaneous'])} |")
    print('# 分裂改变了多少单批策略梯度误差？\n')
    if not neg:
        print('**本次没有一种分裂规则在六项同时 95% 区间下显示整批误差下降。**')
    else:
        print('**同时 95% 区间显示整批误差下降的方案有'+'、'.join(neg)+'。**')
    if pos:
        print('整批误差升高的有'+'、'.join(pos)+'。')
    if len(neg)+len(pos)<6:
        print('跨过零的区间表示这次没能分出差异。')
    print('这项结果只针对第 72,000 轮固定策略和一次完整采样段，训练成功率需要另外测量。\n')
    print('## 和不分裂的差别\n')
    print('数值统一除以不分裂组的方差迹，再乘 100。负的均方误差差表示更接近不分裂组的平均梯度。前缀一列指给副本让位的四条道中，幸存三条的后续优势如何传回抽签前的动作。原样不额外校正，校正指跨越抽签时只对传回的部分乘 4/3。两种计算用同一批轨迹。\n')
    print('| 选源和让位 | 幸存前缀 | 方差差 | 均值偏移平方 | 均方误差差 | 单项 95% 区间 | 六项同时 95% 区间 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    print(*table,sep='\n')
    print('\n加权排序将选源和让位的顺序同时换成当前权重平方乘预计的失败指示方差，无法从这个对照单独归因到其中一处。均值偏移平方用不同批次之间的内积估计，可能出现负的估计值。两个区间都针对均方误差差，计算方法见[预先登记的方案](FREEZE_CN.md)。\n')
    print('## 不分裂组的梯度信噪比\n')
    print('| 计算方式 | 平均梯度范数平方的估计 | 单批方差迹 | 前两列之比 |')
    print('|---|---:|---:|---:|')
    for k,lbl in [('with_entropy','含熵项'),('without_entropy','扣除熵项')]:
        r=d[k]
        print(f"| {lbl} | {r['norm2']:.6g} | {r['variance']:.6g} | {r['snr']:.6g} |")
    print('\n信号用不同批次梯度的内积平均估计。策略的 8 个动作标准差是直接训练的参数。权重按每卡整段归一化后，熵梯度是所有批次共有的常量，扣除它只影响均值。这项描述不能推断优化器会把方差改善转化成多大的成功率变化。\n')
    print('## 采集核对\n')
    print('| 方法 | 进入计分段的平均局龄 | 进入时已有分支或幸存系数 | 计分段的选源次数 | 计分段的额外副本 | 自然完成局 | 其中安全失败 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for m,lbl in NAMES.items():
        r=d['records'][m]
        total=sum(r['incoming'])
        assert total==64*8192 and r['max_logp']==0 and r['totals'][0]==0
        forks,copies=(0,0) if m=='control' else [sum(t[j] for t in r['splits_by_step']) for j in (0,1)]
        print(f"| {lbl} | {r['mean_age']:.2f} | {100*(1.-r['incoming'][2]/total):.2f}% | {forks:,} | {copies:,} | {r['totals'][1]:,} | {r['totals'][3]:,} |")
    print('\n每批两卡各 4,096 道，重新初始化后预跑 352 步，计入随后 32 步的 1,749,136 维策略梯度。四组各用 64 批，全部按对应卡及批次核对首帧、槽号和动作随机状态。求解故障数、重放的对数概率误差均为零。重置后同一批的仿真路径仍可不同。表中原始失败条数含副本及共享前缀，不能当作独立样本数。\n')
    print('[汇总和原件摘要](freeze76formal.json) · [核对和统计](freeze_report.py) · [配对重抽](freeze_stats.py) · [单次分裂的测量方案](SINGLE_CN.md)')


if __name__=='__main__':
    show(json.loads((Path(sys.argv[1])/'freeze76formal.json').read_bytes()))

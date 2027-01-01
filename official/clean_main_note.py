"""Four matched training runs before any supplementary extension."""
import sys
from pathlib import Path

from clean_training_note import read_stage, ORDERS, FILES


def report(rows):
    print('# 训练 2,000 轮后，重抽能减少多少梯度波动')
    print()
    a,b,c=rows[1:]
    print(f"同一池数据内，首个小批的方差在四批重抽、整数配额和加上关键度的整数配额下，分别降低 **{a['var']['reduction']:.2%}、{b['var']['reduction']:.2%}、{c['var']['reduction']:.2%}**。")
    print()
    print(f"四批重抽漏掉训练池中 {1-a['retained']:.2%} 的行，另两种保证每行至少出现一次。三者都按抽取机会补权。整轮里策略实际更新 20 次，参数随之变化，不能把首批降幅当成整轮的降幅。")
    print()
    print('## 固定这轮的模型和数据')
    print()
    print('| 抽法 | 首批均匀抽方差 | 按现有方法抽 | 降幅 | 前四批覆盖 | 整轮覆盖 | 整轮均值误差平方估计 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for x in rows:
        v=x['var']
        y=v['norm'] if x['applied'] else v['uniform']
        print(f"| {x['name']} | {v['uniform']:.6f} | {y:.6f} | {1-y/v['uniform']:.2%} | {x['used']:.2%} | {x['retained']:.2%} | {x['full_error']:.6f} |")
    print()
    print('每轮采 262,144 行，分 20 个小批，每批 65,536 行。原抽法每行正好用五次。四批重抽按梯度大小抽四批，同一名单重复五遍。整数配额则直接分配 20 批的使用次数。最后一组在整数配额基础上，把一半的开局概率交给微调后的关键度模型。')
    print()
    print('每行的入选概率为 π 时，在四行一组中抽出一行，原权重再乘 1/(4π)。固定参数和训练池时，每个指定小批的均值在抽签下都还原该池的平均梯度。整数配额还让 20 批的加权平均逐行还原原池，忽略舍入误差。四批重抽存在整轮抽样误差，末列按四行组的误差向量平方求和估计，组间独立且误差均值为零。')
    print()
    print('方差按双卡策略平均梯度的协方差迹算，含开局权重和熵项。重抽组每轮计，常规组只在第一轮及每 100 轮计。各组训练数据逐步分开，降幅都相对各自同池的均匀抽样。这个量不包括更换训练池带来的波动。')
    print()
    print('## 训练中遇到的失败')
    print()
    print('| 方法 | 结束局 | 失败局 | 其中未使用 | 失败行每局使用次数 | 池内失败权重和 | 折回一遍后 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for x in rows:
        print(f"| {x['name']} | {x['completed']:,} | {x['f']:,} | {x['omitted']:,} | {x['batches']/x['f']:.3f} | {x['w']:,.2f} | {x['total']:,.2f} |")
    print()
    print('这里只数失败或纯超时的终止行。重复使用一个结局不会得到新样本。折回一遍即将 20 批累计贡献除以五。常规开局权重为 1，关键度开局按目标概率与实际概率之比补权。它保证的是从指定分布抽开局时的期望，不能逐项还原另一批轨迹的长度和优势标准化。')
    print()
    print('## 同一份配额，调整先后顺序')
    print()
    print('| 方法 | 顺序 | 前四批平均方差 | 前十批平均方差 | 末次一阶矩方差 |')
    print('|---|---|---:|---:|---:|')
    for x in rows[2:]:
        for label,key in ORDERS:
            y=x['phase'][key]
            print(f"| {x['name']} | {label} | {y['prefix'][3]:.7f} | {y['prefix'][9]:.7f} | {y['m20']:.7f} |")
    print()
    print('在第 1、8、100、500、1,000、1,500、2,000 轮用保存的梯度内积，在固定参数下对随机起点或排列取期望，再对七轮平均。原顺序每行固定使用五次，另外两种共用相同的次数。末次一阶矩采用 β₁ = 0.9，不含偏差校正。')
    print()
    print('## 核对范围')
    print()
    print('均从 84,000 轮同一模型继续到 86,000 轮，种子 80 和 81，每组仿真 524,288,000 步。常规和关键度两组首次运行在第 1,328、510 轮分别触发 384 行约束上限，程序在当轮更新前停止。两组都从起点扩到 512 行重跑。另两组沿用 384 行。只使用全程无溢出的记录，容量差异仍可能引起浮点轨迹差异。测试成功率单独比较。')
    print()
    print('| 方法 | 86,000 轮模型摘要 | 末次学习率 | 训练记录 |')
    print('|---|---|---:|---|')
    for i,(key,x) in enumerate(zip(FILES,rows,strict=True)):
        phase=f'、[顺序](clean{key}FormalPhase130.json)' if i>=2 else ''
        print(f"| {x['name']} | {x['sha'][:12]} | {x['lr']:.6g} | [训练](clean{key}FormalRun130.json){phase} |")


if __name__=='__main__':
    report(read_stage(Path(sys.argv[1]),2000))

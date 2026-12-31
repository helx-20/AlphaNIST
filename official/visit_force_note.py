"""Separate the amount of detected risk from precision at a fixed simulation budget."""
from pathlib import Path
import sys,json
from hashlib import sha256
from visit_measure import PAIRS,LABELS

TAGS={'U':'均匀','P':'原关键度','H':'加历史及成本校准','E':'再加动作末力','D':'再加动作内力'}
NAMES=dict(HP='历史与校准相对原关键度',EH='增加动作末力',DE='再加动作内力',DH='增加全部力记录',DP='全部信息相对原关键度')
COLUMNS=['每万抽失败数','每百万步失败数','回权方差变化（%）','对数损失×1,000']


def interval(x,m=1.):
    a,b=x['joint']
    return f"{m*x['value']:+.3f} [{m*a:+.3f}, {m*b:+.3f}]"


def main(root):
    d=json.loads((root/'visitForce105.json').read_bytes())
    a=d['audit']
    table=d['coverage']
    r=d['statistics']
    v=r['tests']
    assert a['held']==40960 and len(v)==80 and a['n']==194741
    assert all(sha256((root/f).read_bytes()).hexdigest()==h for f,h in {
        **d['scripts'],'VISIT_FORCE_PLAN_CN.md':a['plan'],'peakAudit125formal.json':a['history']}.items())
    assert v['mean_DE_variance']['joint'][1]<0 and v['mean_EH_variance']['joint'][1]<0
    print('# 预测下一局失败，动作内的接触力能补多少信息')
    print()
    print('**保留正式判定，用历史峰值作提示，能看到小幅增益。** 已知任务、关键度、上一局结局、局长和动作末接触力后，'
          '补看动作内部读数，三个后续时段的平均结果是每万抽多遇到 1.34 次失败，估计原分布失败率所需的等步数方差再降 '
          '**0.302%**，同时 95% 区间为下降 0.069% 到 0.536%。')
    print()
    print('这里测的是抽样能把总体失败率估得多准。没有用这些表重训策略，也没有测策略梯度。'
          '不能把 0.302% 当成成功率的增量。')
    print()
    print('## 用到哪些旧记录')
    print()
    print('在十万轮动态重开策略的训练库记录中，每个初态只有一次历史。用十万至十万四千轮的两卡首次复访拟合。'
          '204,800 个拟合初态中，194,741 个满足两卡条件。另留出 40,960 个初态，每任务 8,192 个。'
          '拟合完成后，用同一组系数在随后三段实训日志上回算。每段只用两卡各自第一次从头走的完整局，起步时至少还留 350 步，不用读档重试。')
    print()
    print('| 实训窗口（千轮） | 可比初态 | 占留出 | 两卡失败 | 其中安全失败 | 纯超时 |')
    print('|---|---:|---:|---:|---:|---:|')
    for k,u in table.items():
        print(f"| {int(k)-4}–{k} | {u['n']:,} | {100*u['n']/a['held']:.2f}% | {sum(u['fail']):,} | {sum(u['safety']):,} | {sum(u['fail'])-sum(u['safety'])} |")
    print()
    print('每局按原规则判分，以动作末为准。为分析历史，在每个 40 毫秒动作内每 1.25 毫秒读一次力。'
          'E 只读最后一次，D 再加前 31 次。取最大值、前八步最大值和超过 5、20 牛的动作数。'
          'D 另看是否超过 50 牛和是否连续两次越过 50 牛。只在历史成功时使用力特征，失败历史保留原分类。')
    print()
    print('## 同一批数据上换抽样表')
    print()
    print('五任务等重。每个任务一半均匀，一半按分数抽，权重为目标概率除以实际抽样概率，最大不超过 2。'
          'P 用十万轮保存的关键度，按任务重新分配份额。H 用任务、原关键度、历史结局和步数校准复访失败概率，并预测复访局长。'
          'H、E、D 都先除以预测局长，再开平方，分数为 √(失败概率 / 步数)，三者用同一份局长预测。')
    print()
    print('| 末轮（千） | 信息 | 每万抽失败数 | 平均步数 | 每百万步失败数 | 方差比 | 对数损失×1,000 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for k,row in table.items():
        for j,label in TAGS.items():
            u=row['methods'][j]
            nll='—' if j=='U' else f"{1000*u['nll']:.3f}"
            print(f"| {k} | {j} {label} | {u['draw']:.2f} | {u['cost']:.2f} | {u['per_step']:.2f} | {u['ratio']:.5f} | {nll} |")
    print()
    print('方差比用同窗均匀抽样作分母。设 a 为抽样概率除以目标概率，F 是一次尝试的失败指示，T 是局长。'
          '按目标分布计算 E[aT] × (E[F/a] − E[F]²)。F 的平方等于 F，先逐次计入再汇总。同一初态在两张卡的失败指示不能先平均再平方。')
    print()
    print('## 三段平均值与不确定性')
    print()
    print('正数表示前一种方案数值较大。方差、对数损失越小越好。相对方差差值在每段分别计算后等权平均。')
    print()
    print('| 比较 | 每万抽失败数差 | 每百万步失败数差 | 方差变化（%） | 对数损失差×1,000 |')
    print('|---|---|---|---|---|')
    for pair in PAIRS:
        print('| '+pair+' '+NAMES[pair]+' | '+' | '.join(interval(v['mean_'+pair+'_'+m],1000 if m=='nll' else 1) for m in LABELS)+' |')
    print()
    print('全方案相对原关键度每万抽少遇到约 32 次失败，回权方差反而降约 4.93%。过于集中在少数初态会让其他初态的单次权重偏大。'
          'H 已降约 4.39%，这里同时换了校准、历史输入和成本折算，不能全归给某一种信息。'
          '单看新增力读数，动作末和动作内两项降幅分别约 0.27%、0.30%。对数损失上，动作内读数的额外作用区间包含零。')
    print()
    print(f"按初态配对 10,000 次。三段同一初态共用一个正负号，未访问的初态不贡献该段变化。计入任务内分数重新归一化，"
          f"80 项同时区间临界倍数 {r['critical']:.5f}。用 400 个数值导数核了计算。区间固定预测和训练过程，未覆盖换种子、缺访和重新拟合。")
    print()
    print('## 每段方差比如何变化')
    print()
    print('| 比较 | 104–108 千轮 | 108–112 千轮 | 112–116 千轮 |')
    print('|---|---|---|---|')
    for pair in PAIRS:
        print('| '+pair+' '+NAMES[pair]+' | '+' | '.join(interval(v[k+'_'+pair+'_variance']) for k in table)+' |')
    print()
    print('各格为相对变化百分数。三段中模型持续演化，后段是对同一组历史信号的再次检查，三段都来自同一条训练线。'
          '现有数据不支持为了这些峰值修改正式超力判定。')
    print()
    print('[方案](VISIT_FORCE_PLAN_CN.md) · [80 项完整结果与系数](visitForce105.json) · [复算](visit_force.py)')


if __name__=='__main__':
    main(Path(sys.argv[1]))

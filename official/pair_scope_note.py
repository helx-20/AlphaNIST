"""Display measured coverage, current coupling and the ideal conditional bound."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from pair_scope import main as calculate
from mirror_table_joint import NAMES

LABELS={'risk':'原风险表','ten':'十档表','slot':'逐槽表'}
RISK='6def247fa15aede731c678575750163d45e00e0a12b295a0803f08cc8ec288e7'
FIELDS=(('coverage','独立重抽能触及的方差占比'),('gross_i','独立二分毛节省'),('gross_m','反向二分毛节省'),
        ('cost_paid','折回同样步数时扣掉的部分'),('net_i','独立二分净节省'),('net_m','反向二分净节省'),
        ('rho','实测的条件协方差迹比'),('target_rho','名单不变时净省 10% 所需的迹比'),
        ('needed_share','迹比和成本不变时净省 10% 所需的覆盖率'),
        ('ideal_net','理论上两路完全抵消时的净节省'),('target_gap','完全抵消时比 10% 多多少'))


def display(x,k):
    def f(v):
        if k in ('rho','target_rho'):
            return f'{v:.3f}'.replace('-','−')
        if k=='target_gap':
            return f'{100*v:+.3f}'.replace('-','−')
        return f'{100*v:.2f}%'.replace('-','−')
    l,h=x['joint']
    return f"{f(x['value'])} [{f(l)}, {f(h)}]"


def describe(d):
    for k,r in d.items():
        print(f"\n## {LABELS[k]}\n")
        print(f"候选道共有 {r['starts']:,} 个新开局，相同时长内选了 {r['chosen']:,} 个来源，"
              f"两者之比为 {r['share']:.2%}。独立二分多用 {r['cost_i']:.3%} 的步数，"
              f"反向二分多用 {r['cost_m']:.3%}。每列都与本表不分裂比较。\n")
        print('| 同一批开局的估计 | 原始梯度 | 按固定 Adam 分母缩放 |')
        print('|---|---:|---:|')
        for name,label in FIELDS:
            a,b=[display(r['values'][axis][name],name) for axis in ['raw','adam']]
            print(f"| {label}{'，百分点' if name=='target_gap' else ''} | {a} | {b} |")
        print(f"\n本表 22 项同时区间的临界倍数为 {r['critical']:.5f}。")
        if k=='risk':
            print('\n原风险表上，两路输入的高斯噪声虽然符号相反，原始梯度的条件协方差迹比只有 −0.076。'
                  '动作经过不同的状态转移和优势计算，整条轨迹的梯度很难正好反向。保持同一名单和成本，'
                  '净省 10% 约需 −0.720。固定 Adam 分母这一列的理想点估计不到 10%，'
                  '但与 10% 的差值区间含零，不能断言其理论界必定低于 10%。')


def render(root,mode):
    assert mode in ('risk','all')
    raw=(root/'pairScope76risk.json').read_bytes()
    assert sha256(raw).hexdigest()==RISK
    d=json.loads(raw)
    if mode=='all':
        d2=json.loads((root/'pairScope76all.json').read_bytes())
        assert d2['risk']==d['risk']
        d=d2
    assert list(d)==list(LABELS)[:1 if mode=='risk' else 3]
    assert d==calculate(root,[r['parent'] for r in d.values()])
    print('# 分裂的收益受到哪些限制\n')
    print('在第 72,000 轮的[原风险表试验](FORK_MIRROR_RESULT_CN.md)中，'
          '现有名单能触及约 16.9% 的原始梯度方差。独立二分只消掉其中一半，'
          '反向配对把毛节省从 8.45% 提高到 9.09%。扣除新增步数后，净节省 4.27%。'
          '扩大覆盖、提高两路抵消程度、缩短副本时长，都会影响最后的结果。')
    if mode=='all':
        print('\n另两表为[同样规则的独立复测](MIRROR_TABLES_RESULT_CN.md)。')
    print('\n10% 是用来倒算所需变化的例子。下表使用正数表示节省。方括号给出每张表内部的 95% 同时区间。')
    describe(d)
    print(r"""
## 从三个分支计算

固定分裂前全部已知信息，包括本次入选事件。分支 A 与 B 使用反向噪声，C 独立。令 $V$ 为不分裂的每开局方差项。用 AC、BC 这两对的平均估计独立二分毛节省占比 $i$，AB 估计反向毛节省占比 $m$。每对的节省是带权梯度差平方的四分之一。保留分裂对同一更新段内前缀的影响，原始记录用独立的两个中心交叉计算。

在各分支条件边际相同、独立分支的条件协方差为零的模型下，设 $v$ 是已选来源的条件方差迹之和，$c$ 是反向两路的条件协方差迹之和。二者均包含开局权重平方，以全部候选新开局为分母。于是

$$
i=\frac{v}{2V},\qquad m=\frac{v-c}{2V},\qquad \rho=\frac{c}{v}=1-\frac{m}{i}.
$$

这里的 $2i$ 描述现有名单的覆盖。其余波动也包括未选中的状态，换名单后仍可能触及。$\rho$ 是在各状态内减去条件均值后先汇总再做的比值，不能用动作噪声的相关系数代替。

令 $d$ 为反向组新增步数与原步数之比。折算到相同仿真步数，净节省是 $m(1+d)-d$。由两路中心化梯度的和的平方非负，$c\ge -v$，理想净节省最多为 $2i(1+d)-d$。仅当两路中心化梯度完全相反时取等号，并无这类耦合必然存在的保证。固定名单与边际分布也固定了期望成本，本页用反向组实测步数估计。

- 固定名单和成本，净省 10% 要求 $\rho\le 1-(0.10+d)/[(1+d)i]$。
- 假设成本和迹比不变，则需覆盖率至少为 $2(0.10+d)/[(1+d)(1-\rho)]$。实际换名单会同时改变这三个量。
- 直接重抽 $2i(1+d)-d-0.10$ 估计最后一行，避免通过带有随机分母的量判断理论界。

每张表独立按三个连续的 96 批分段。在各段内配对重抽双卡批 10,000 次，先汇总再重算所有比值。取两尺度 22 项最大绝对标准化偏差的 95% 分位。各表之间没有合并控制。已看原表结果，区间用于解释机制。理论式针对真实中心和同边际的条件模型，双中心估计与有限样本没有强制截到理论范围内。区间不含中心拟合、训练波动、同批不同开局之间的协方差或后续优化器更新。
""".rstrip())


if __name__=='__main__':
    render(Path(sys.argv[1]),sys.argv[2])

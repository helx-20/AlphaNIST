"""Rebuild each estimate from the interval totals and verify the logged arm."""
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from duration_forward import LAWS, report

LABELS=dict(uniform='全库均匀',actual='实际更新风险表',static='初始分档＋历史',
            updated='更新分档＋历史',duration='更新分档＋历史，按局长校正')


def verify(folder):
    d=json.loads((folder/'durationForward63.json').read_bytes())
    assert tuple(d['order'])==LAWS and d['method']=='flowplain' and d['budget']==5000
    assert (d['tail'],d['strength'],d['bands'],d['half'])==(350,8,32,28800)
    raw=(folder/'cohort635000flowplain.json').read_bytes()
    assert sha256(raw).hexdigest()==d['cohort']
    ref=json.loads(raw)
    assert d['audit']==ref['source']==sha256((folder/'SearchFlowplainS66U5000.json').read_bytes()).hexdigest()
    assert list(d['windows'])==[str(i) for i in range(55,60)]
    for w,z in zip(d['windows'].values(),ref['windows'],strict=True):
        r=z['resolved']
        lo=r['first_birth']
        sums={m:np.zeros((3,5)) for m in LAWS}
        for b in w['blocks']:
            assert b['lo']==lo<=b['hi'] and b['last_used']==(lo-351 if lo else None)
            assert b['version']==int(lo>64000)+int(lo>128000)
            lo=b['hi']+1
            n,s,t,c=b['counts']
            for m,row in b['proposals'].items():
                assert len(row['sha'])==64
                a=np.array(row['values'])
                np.testing.assert_allclose(a[0,-1],c,atol=1.e-5,rtol=0)
                if m=='actual':
                    np.testing.assert_allclose(a[0],[s+t,s,t,n,c])
                sums[m]+=a
            if b['version']==0:
                assert b['proposals']['updated']==b['proposals']['static']
        assert lo==r['last_birth']+1
        np.testing.assert_allclose(sums['actual'][0,:4],[r['paths'],r['safety'],r['timeout'],r['starts']])
        assert {m:report(v) for m,v in sums.items()}==w['methods']
    return d


def render(folder):
    d=verify(folder)
    w=d['windows']
    last=w['59']['methods']
    a,b=(last[k] for k in ('updated','duration'))
    print('# 根据此前的局长调整全库抽样\n')
    print(f'在第 58,000 至 59,000 轮的同一批训练开局上，按局长校正后，预计每万步的有效失败数从 '
          f'{a["effective_per_10k"][0]:.3f} 增至 {b["effective_per_10k"][0]:.3f}。'
          f'其中安全失败从 {a["effective_per_10k"][1]:.3f} 增至 {b["effective_per_10k"][1]:.3f}，'
          f'纯超时却从 {a["effective_per_10k"][2]:.3f} 降至 {b["effective_per_10k"][2]:.3f}。'
          '这项调整带来的总量增幅很小，代价是接触更少的超时局。'
          '这些数衡量失败权重的集中程度，不能推断最终策略成功率。\n')
    print('## 每万步有效失败数\n')
    print('| 全库抽样 | 至 55,000 | 至 56,000 | 至 57,000 | 至 58,000 | 至 59,000 |')
    print('|---|---:|---:|---:|---:|---:|')
    for m,label in LABELS.items():
        print(f'| {label} | '+' | '.join(f'{x["methods"][m]["effective_per_10k"][0]:.3f}' for x in w.values())+' |')
    print('\n## 最后一千轮的每万步估计\n')
    print('| 全库抽样 | 平均步数 | 原始失败 | 安全失败 | 纯超时 | 有效失败 | 有效安全失败 | 有效纯超时 | 步权重有效比例 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for m,v in last.items():
        cols=[*v['raw_per_10k'],*v['effective_per_10k']]
        print(f'| {LABELS[m]} | {v["length"]:.2f} | '+' | '.join(f'{x:.3f}' for x in cols)+f' | {v["step_ess"]:.2%} |')
    print('\n有效数分三次计算，分项不相加。第二次更新与关熵同时开始，末段较前一段的变化不能归给某一个因素。\n')
    print('## 怎样避免用后来的结果选开局\n')
    print('取[两次更新、只重采初态](GLOBAL_CN.md)的 5,000 轮训练记录。'
          '第 56,000 和 58,000 轮结束时更新分类器。每次更新后，用当时全库开局概率的次序重建 32 个风险档。'
          '它与分类器分数单调对应，同概率归在同一档。初始分档这一列始终用最初的次序。'
          '所有候选都用同一份实际历史作比较，抽样时没有任务标签或配额。\n')
    print('前 1,000 轮每 100 轮更新一次开局表，此后每 500 轮一次。第一次更新前沿用实际开局表。'
          '每条道的相邻重置之差为局长。只有已经留满 350 步的开局可以更新历史，局长与成败同时纳入。'
          '新记录权重为一，旧记录按 900 轮半衰期衰减。按出生时的实际概率 $q_0$ 加权 $1/(Nq_0)$，'
          '求出同档平均失败率和局长。以各自同档均值作 8 局先验，与逐槽实际计数合并，得到失败率 $f$ 与局长 $L$。\n')
    print('三种用历史的方案都保留一半全库均匀。其余一半前两种按 $\\sqrt f$ 抽，'
          '最后一种按 $\\sqrt{f/L}$ 抽。对每一千轮的开局留足 350 步，遇到换表时细分时段，换表当步仍用旧概率。'
          '令 $q$ 为候选开局概率，$T$ 为记录的局长，$B$ 为该段保留开局的实际步数。'
          '按 $a=(q/q_0)B/\\sum[(q/q_0)T]$ 把各段对齐到相同步数。汇总时用五任务等权目标 $p$，权重 $w=p/q$。'
          '原始失败数为 $\\sum aF$，有效失败数为 $(\\sum aFw)^2/\\sum aFw^2$，均折合到每万步。'
          '这里 $F$ 依次取全部失败、安全失败、纯超时的标记。\n')
    print('若所有真实风险和局长都已知，且不限制抽样形式，$q_i\\propto p_i\\sqrt{f_i/L_i}$ 能最小化'
          '二阶矩指标 $(\\sum_i q_i L_i)(\\sum_i p_i^2 f_i/q_i)$。我们保留均匀底座，'
          '只在估计目标时用 $p$，且风险和时长均需预测。实际候选没有最优保证。'
          '这项诊断固定了训练中的策略、历史和开局结果，没有模拟改变抽样后训练的反馈，未读取五库成绩。\n')
    print('[分段汇总](durationForward63.json) · [前向估计](duration_forward.py) · [边界和逐条复算测试](test_duration_forward.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))

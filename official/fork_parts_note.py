"""Render the frozen task attribution from the checked aggregate, with no training logs."""
from pathlib import Path
import json,sys
from hashlib import sha256


def pct(z):
    return f'{z*100:+.4f}%'


def ci(q):
    return '['+', '.join(map(pct,q['joint']))+']'


def render(root):
    x=json.loads((root/'forkParts76.json').read_text())
    base=(root/'head76formal.json').read_bytes()
    assert sha256(base).hexdigest()==x['source'] and x['count']==35
    src=json.loads(base)['statistics']['comparisons']['all']
    z=x['counts']
    y=x['parts']
    key='head_minus_duration'
    tasks=['大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45']
    r=y[key][-1]
    assert r['joint'][1]<0 and src[key]['joint'][0]<0<src[key]['joint'][1]
    print('# 学习打分选了更少的 RJ45 分支，省下的步数是否值得')
    print()
    print('复用[第 72,000 轮冻结模型的双路试验](FORK_HEAD_RESULT_CN.md)。在相同开局和 3,072 个名额下，'
          '学习打分选了 84 个 RJ45 来源，时长校正选了 906 个。两者有 71 个重合，名单没有完全包含关系。')
    print()
    print(f"在不分裂的方差基准上，RJ45 这一项因占用减少而降低 {pct(-r['charge']).lstrip('+')}，"
          f"因少获得梯度方差收益而增加 {pct(-r['saving']).lstrip('+')}。净变化 **{pct(r['net'])}**，"
          f"同时 95% 区间 {ci(r)}。在这里，省下的步数抵得过少获得的收益。")
    print()
    print(f"五项合计净变化 {pct(src[key]['net'])}，按原报告的同时区间 {ci(src[key])} 仍跨零。"
          "这项拆分用于理解两份名单。不能推出减少 RJ45 名额就能提高策略成功率，训练仍然跨任务统一选源。")
    print()
    print('## RJ45 的哪些来源不一样')
    print()
    print('| 来源 | 数量 | 额外步数合计 | 每份步数 | 节省的梯度方差合计 | 每步节省 |')
    print('|---|---:|---:|---:|---:|---:|')
    for k,n in [('common','共同入选'),('head_only','仅学习打分'),('duration_only','仅时长校正')]:
        a=z[k][-1]
        c,d,g=a['n'],a['steps'],a['gain']
        print(f'| {n} | {c} | {d:,.1f} | {d/c:.1f} | {g:,.0f} | {g/d:.1f} |')
    print()
    print('每个来源用两条后缀的平均步数估计额外成本，梯度方差收益已乘开局权重平方。共同入选的来源共用两条实测后缀，步数和收益相减时逐项抵消。只被学习打分选中的 13 个来源很少，其每步收益只作描述。')
    print()
    print('## 按分裂来源的任务分摊两种名单之差')
    print()
    print('所有差值都取学习打分减时长校正，按不分裂方差的百分比报告。净变化等于步数变化的影响减去方差节省量的变化，负数有利。')
    print()
    print('| 来源任务 | 共同 | 仅学习 | 仅时长 | 步数变化的影响 | 方差节省量的变化 | 净变化 | 同时 95% 区间 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for i,(t,a) in enumerate(zip(tasks,y[key],strict=True)):
        counts=' | '.join(f"{z[k][i]['n']:,}" for k in ('common','head_only','duration_only'))
        print(f"| {t} | {counts} | {pct(a['charge'])} | {pct(a['saving'])} | {pct(a['net'])} | {ci(a)} |")
    print()
    print(r"""## 计算方法

不分裂时，每个开局的平均成本是 $C$，原始策略梯度方差为 $V$。名单 A 和 B 都按全体候选开局计算每个任务带来的额外成本 $d_t$ 和节省 $g_t$。令 $\bar d$、$\bar g$ 分别等于两份名单合计成本、合计节省的中点。差值 $\Delta$ 取 B 减 A。将固定总仿真步数下的 $(C+d)(V-g)$ 作差，再除以 $CV$，得到各任务贡献之和

$$ \sum_t \frac{\Delta d_t(V-\bar g)-\Delta g_t(C+\bar d)}{CV}. $$

这是精确恒等式，交叉项由两边平均分摊。也等于把五个任务的名单分别替换，穷举全部 120 种替换顺序后取每项的平均变化。这样的拆分不要求任务梯度正交。这里用的是独立开局、冻结策略的方差近似，未模拟在训练中重排名额。

四个决策时点各有 16 个双卡批次。沿用原试验的 10,000 次分层配对重抽，逐次核对分项和等于完整差。四种名单各自对不分裂的四项比较、学习打分对另外三种名单的三项比较，各拆成五个任务。对这 35 项按标准误缩放，取最大绝对偏差的 95% 分位数。原报告整份名单的区间沿用原来的比较族。此处属于看过总结果后的探索性拆分，区间不涵盖重复训练差异。

[分项汇总](forkParts76.json) · [复算程序](fork_parts.py) · [排列与重合检查](test_fork_parts.py)""")


if __name__=='__main__':
    render(Path(sys.argv[1]))

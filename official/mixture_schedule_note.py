"""Render the frozen-trajectory diagnostic, including both meanings of reset-weighted proportions."""
from pathlib import Path
import json
import sys

from mixture_schedule import check,digest,STEM,NAMES,TITLES
from uniform_strength_note import verify

STAGES=('54,000 至 56,000','56,000 至 58,000','58,000 至 59,000')


def render(folder):
    d=json.loads((folder/'mixtureSchedule63.json').read_bytes())
    assert set(d['anchors'])=={STEM+'.json','uniformTransfer63.json','uniformBudget63.json','uniformStrength63.json'}
    assert all(digest(folder/k)==v for k,v in d['anchors'].items())
    verify(folder)
    check(d)
    rows=d['plans']
    step=rows['staged']
    constant=rows['quarter']
    pct=step['budget']['ess_per_10k'][0]/constant['budget']['ess_per_10k'][0]-1
    print('# 减弱早期开局的风险抽样，固定步数下会发生什么？\n')
    print(f"按训练轮数平均，固定 25% 和分段提高都把四分之一的开局概率分给风险抽样。"
          f"按估计的开局数加权，分段提高为 {step['per_draw']:.2%}。"
          f"相对固定 25%，分段提高的每万步有效失败数相差 {pct:+.2%}。"
          "两种方案都还没有在这里训练，不能由此判断哪种能提高最终成功率。\n")
    print('取更新 criticality、不分裂的原训练在 54,000、56,000、58,000 轮产生的全库风险表，'
          '只改变风险抽样在混合分布中的占比。余下概率按 262,144 个槽等分。'
          '用全库均匀 PPO 训练中随后出现的开局、局长和结局估算，未读取测试结果。'
          '所有方法沿用五任务等权目标，不给每项任务设开局配额。\n')
    print('## 相同的 5,000 轮仿真预算\n')
    print('| 方案 | 轮均占比 | 按预计开局数 | 各段总变差的加权均值 | 合并后的总变差 | 每万步失败 | 有效失败 | 有效安全失败 | 有效纯超时 | 步权重有效比例 |')
    print('|---|'+'---:|'*9)
    for k,v in rows.items():
        x=v['budget']
        print('| '+NAMES[k]+' | '+' | '.join(f"{v[j]:.2%}" for j in ('per_step','per_draw','weighted_tv','pooled_tv'))
              +' | '+' | '.join(f'{i:.4f}' for i in (x['per_10k'][0],*x['ess_per_10k']))+f" | {x['step_ess']:.2%} |")
    print('\n这里的占比是分配给“按风险抽取”这一分布的概率。每个槽都可能被均匀部分或风险部分抽到。'
          '总变差为逐槽概率与全库均匀概率之差的绝对值之和的一半。先求各段总变差再按预计开局数加权，'
          '与先将三张表按相同权重合并再算总变差，数值可以不同。\n')
    print('原 50% 训练的三段实际开局数为 '+'、'.join(f'{v:,}' for v in d['stage_draws'])
          +f"。如果把这三段开局数直接套在分段方案上，会得到 {step['donor_counts']:.2%}。"
          '改变分布也会改变局长，因此上表根据每段的估计局长重新计算了开局数。实际比例要在重新训练时记录。\n')
    print('## 每段的局长、失败和权重\n')
    print('| 训练轮次 | 方案 | 风险占比 | 对均匀总变差 | 平均局长 | 每万步失败 | 有效失败 | 有效安全失败 | 有效纯超时 |')
    print('|---|---|'+'---:|'*7)
    for j,phase in enumerate(STAGES):
        for k,v in rows.items():
            seg=v['segments'][j]
            x=seg['budget']
            print(f"| {phase} | {NAMES[k]} | {seg['mass']:.1%} | {seg['tv']:.2%} | {x['length']:.2f} | "
                  +' | '.join(f'{f:.4f}' for f in (x['per_10k'][0],*x['ess_per_10k']))+' |')
    print('\n## 开局时五个任务的概率\n')
    print('| 训练轮次 | 方案 | '+' | '.join(TITLES)+' |')
    print('|---|---|'+'---:|'*5)
    for j,phase in enumerate((*STAGES,'按预计开局数合并')):
        for k,v in rows.items():
            part=v if j==3 else v['segments'][j]
            print(f'| {phase} | {NAMES[k]} | '+' | '.join(f'{f:.2%}' for f in part['task'])+' |')
    print('\n## 如何解读这个对照\n')
    print('每次使用当时已经得到的表，筛掉建表时已经消耗的随机数，按开局时刻保留后续有完整 350 步观察机会的记录。'
          '先把[分段统计](UNIFORM_STRENGTH_CN.md)的每个千轮窗口折算为 262,144,000 步，再合并权重和、'
          '权重平方和。有效失败数等于失败权重总和的平方除以失败权重平方和，最后折算为每万步。'
          '总体与分类型分别计算，两个有效数不能直接相加。\n')
    print('分段方案的三段占比分别为 12.5%、25% 和 50%。这样能保持与固定 25% 相同的轮均占比，'
          '同时保留原方法的收尾占比。两次更新都可能在新的训练中学出不同的表。'
          '离线计算没有模拟这种反馈。[此前八条训练](CATALOG_YIELD_CN.md)里，权重有效数与最终成功率的排名并不一致。'
          '本表只描述抽样，不能用来决定方法是否胜出。\n')
    print('[汇总数据](mixtureSchedule63.json) · [计算](mixture_schedule.py) · [测试](test_mixture_schedule.py) · '
          '[等步数估计](UNIFORM_BUDGET_CN.md)')


if __name__=='__main__':
    render(Path(sys.argv[1]))

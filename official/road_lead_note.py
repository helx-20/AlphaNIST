"""Human-readable training composition. All rates count unweighted completed attempts."""
from pathlib import Path
import json,sys
import numpy as np
from road_lead import run

def stage(r):
    u=r['end']//1000
    return f'{u-3}–{u}'


def render(root,end):
    name=f'roadLead117{end}.json'
    d=json.loads((root/name).read_bytes())
    assert d==json.loads(json.dumps(run(root,end),allow_nan=False))
    rows=d['stages']
    total=d['all']
    late=rows[-1]
    print(f'# 训练到 {end/10:g} 万轮，动态重开实际在练什么？\n')
    print('在同一份安全失败存档上，第一次从失败前 4 步重开。指定的重开局成功，下次就靠近原失败时刻一档。'
          '安全失败或纯超时，下次就往前多留一档。只在 2、4、8 步中选择。新安全失败可以替换存档，重新从 4 步开始。'
          '普通开局仍会穿插出现。每四千轮重新起一段训练，存档从空开始。\n')
    print(f"末段每 100 次完成的重开里，约 {100*late['restart_frac'][0]:.1f} 次从提前 2 步开始，"
          f"{100*late['restart_frac'][2]:.1f} 次从提前 8 步开始。后者占全部重开失败的 {100*late['failure_frac'][2]:.1f}%。"
          '曾反复遇到困难的存档更可能退到 8 步，两档遇到的场景难度不同。\n')
    print('## 每段的重开次数和失败分布\n')
    print('按已完成的重开局各计一次。前两列比例分母是本段完成的重开数，后两列比例分母是其中失败的总次数。未单列的比例归入提前 4 步。\n')
    print('| 千轮 | 完成重开 | 2 步占比 | 8 步占比 | 重开失败 | 其中 2 步 | 其中 8 步 | 总失败率 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for r in rows:
        p,q=r['restart_frac'],r['failure_frac']
        print(f"| {stage(r)} | {r['done']:,} | {p[0]:.2%} | {p[2]:.2%} | {r['failures']:,} | {q[0]:.2%} | {q[2]:.2%} | {r['overall']:.2%} |")
    print('\n## 每个时点的结果\n')
    print('在所有训练段合计。把已分配但未执行第一步的、已经执行但尚未结束的都排除。表中均为原始局数，没有乘训练权重。\n')
    print('| 提前量 | 成功 | 安全失败 | 纯超时 | 档内失败率 | 完成数占比 | 失败数占比 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for i,lead in enumerate(d['levels']):
        s,h,t=total['completed'][i]
        print(f"| {lead} 步 | {s:,} | {h:,} | {t:,} | {total['failure_rate'][i]:.2%} | {total['restart_frac'][i]:.2%} | {total['failure_frac'][i]:.2%} |")
    print('\n## 重开失败率为什么变化\n')
    print('每段的总体失败率等于三档各自的完成数占比乘档内失败率，再求和。把两段的差分成两部分。'
          '一部分按两段平均档内失败率计算各档占比变化的影响，另一部分按两段平均占比计算各档内失败率变化的影响。两项相加精确还原总差。\n')
    print('| 千轮比较 | 后段减前段 | 占比变化项 | 档内变化项 |')
    print('|---|---:|---:|---:|')
    windows=[(rows[0],d['first_last'])]
    if end>100:
        windows.append((rows[3],d['from100']))
    for before,parts in windows:
        print(f"| {stage(late)} 减 {stage(before)} | {parts['net']*100:+.3f} 个百分点 | {sum(parts['mix'])*100:+.3f} 个百分点 | {sum(parts['rates'])*100:+.3f} 个百分点 |")
    print('\n## 哪些结果真的改变了时点\n')
    print('同一张卡上同一个存档可以同时供多局练习。最先启动的一局负责调整时点，同时启动时取最小道号。'
          '若这局完成前旧档已失效，不允许改动新档。表内只记指定局完成时仍有效的更新，后续可能被新存档覆盖，无法据此认定下一局实际读到这个时点。\n')
    print('| 原时点 | 设为 2 步 | 设为 4 步 | 设为 8 步 | 另有旧档失效 |')
    print('|---|---:|---:|---:|---:|')
    for i,lead in enumerate(d['levels']):
        a,b,c=total['next_lead'][i]
        print(f"| {lead} 步 | {a:,} | {b:,} | {c:,} | {np.sum(np.asarray(total['decisions'])[i,:,0]):,} |")
    print(f"\n共 {total['done']:,} 次重开完成，其中 {total['switches']:,} 次调整了一档，{total['clipped']:,} 次停在边界，"
          f"{total['obsolete']:,} 次是已失效的指定局，{total['undesignated']:,} 次不负责决定时点。另有 {total['pending']:,} 次分配后未执行，"
          f"{total['unfinished']:,} 次开局后尚未结束。\n")
    print('这里统计的是训练中从失败附近重开的数据。各档的失败率受状态难度、重访次数和策略变化共同影响。'
          '不能据此断言固定在 2 步会更好。判断方法是否提高装配成功率，仍看五库从头开局的配对评测。\n')
    print(f'[时点规则](RETRY_CLOCK_CN.md) · [长训对照](ROAD_PLAN_CN.md) · [逐段数据]({name}) · [核算代码](road_lead.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]),int(sys.argv[2]))

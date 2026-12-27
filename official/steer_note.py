"""Render descriptive and simultaneous estimates for the frozen mean-only controller."""
import json,sys
from pathlib import Path
from fixed_five import TASKS
from steer_panel import PINS,LOCK,WRAP,verify,digest
from steer_stats import ORIGINAL,ORDER,NAMES,PAIRS,SEED

LABEL=('原策略','顺向两倍','顺向一倍','反向两倍')
TASK=('大齿轮','16 毫米方销','12 毫米方销','8 毫米圆销','RJ45')


def run(root):
    source=root/'steerFive90.json'
    r=json.loads(source.read_bytes())
    verify(r)
    assert r['protocol']==LOCK==digest(root/'STEER_CN.md') and r['wrapper']==WRAP and r['operator']==PINS
    assert all(digest(root/k)==s for k,s in r['files'].items())
    d=r['stats']
    assert list(ORDER)==d['order']==r['order'] and d['primary']==NAMES[0]
    assert d['seed']==SEED and d['draws']==5000 and tuple(d['items'])==NAMES
    assert d['family']==5 and tuple(r['tasks'])==TASKS
    items=d['items']
    m=items[NAMES[0]]
    assert (m['joint'][0]>0)==d['passed']
    total=[r['totals'][k] for k in ORDER]
    p,q=total[:2]
    n=q['success']-p['success']
    assert n==m['net']==m['gained']-m['lost']
    assert n==-m['safety']-m['timeout']==sum(m['by_task'])
    assert abs(n/1024.-m['pp'])<1.e-10
    def rate(x):
        return f"{x['macro']:.4%}"
    def ci(x):
        a,b=x['joint']
        return f'[{a:+.4f}, {b:+.4f}]'
    status='通过预定判据' if d['passed'] else '未通过预定判据'
    print('# 保持原噪声，直接调整动作均值的五库结果')
    print()
    print(f"**主比较{status}。** 同一份 72,000 轮模型，顺向两倍从 {rate(p)} 到 {rate(q)}，净增 {n:,} 局，成功率差 {m['pp']:+.4f} 个百分点，五项同时 95% 区间 {ci(m)}。")
    print()
    print(f"其中 RJ45 净增 {m['by_task'][-1]} 局，其余四任务合计 {sum(m['by_task'][:-1]):+d} 局。安全失败变化 {m['safety']:+d} 局，纯超时变化 {m['timeout']:+d} 局。分项仅用于描述，不能单凭合计结果断言所有任务都受益。")
    print()
    print('## 成绩')
    print()
    print('每种策略 102,400 局，五库各 20,480 局，每任务也各 20,480 局。安全异常优先。只比较限时内的干净成功，不奖励提早完成。')
    print()
    print('| 均值修正 | 成功率 | 成功 | 安全失败 | 纯超时 |')
    print('|---|---:|---:|---:|---:|')
    for k,v in zip(LABEL,total,strict=True):
        print(f"| {k} | {rate(v)} | {v['success']:,} | {sum(v['safety']):,} | {sum(v['timeout']):,} |")
    print()
    print('| 比较 | 转为成功 | 丢失成功 | 净增局数 | 差，百分点 | 同时 95% 区间 |')
    print('|---|---:|---:|---:|---:|---:|')
    for key,(left,right) in zip(NAMES,PAIRS,strict=True):
        x=items[key]
        assert (x['left'],x['right'])==(ORDER[left],ORDER[right])
        assert total[left]['success']-total[right]['success']==x['net']==sum(x['by_task'])==sum(x['by_bank'])
        print(f"| {LABEL[left]}减{LABEL[right]} | {x['gained']} | {x['lost']} | {x['net']:+d} | {x['pp']:+.4f} | {ci(x)} |")
    print()
    print('## 顺向两倍的逐局变化')
    print()
    print('| 任务 | 原成功率 | 修正后 | 成功净增 | 安全失败变化 | 纯超时变化 |')
    print('|---|---:|---:|---:|---:|---:|')
    for j,k in enumerate(TASK):
        u,v=[x['by_task'][j]/20480 for x in (p,q)]
        change=[q[n][j]-p[n][j] for n in ('by_task','safety','timeout')]
        assert sum(change)==0 and change[0]==m['by_task'][j]
        print(f"| {k} | {u:.3%} | {v:.3%} | {change[0]:+d} | {change[1]:+d} | {change[2]:+d} |")
    print()
    print('五库按 8741、2454000、2454100、2454200、2454300 的顺序，成功局数变化依次为 '+'、'.join(f'{v:+d}' for v in m['by_bank'])+'。')
    print()
    print('下表按原策略结局分行、顺向两倍结局分列。同一初态重复出现时保留每道结果。')
    print()
    print('| 原结局 | 成功 | 安全失败 | 纯超时 |')
    print('|---|---:|---:|---:|')
    for j,k in enumerate(('成功','安全失败','纯超时')):
        counts=[sum(v[j][i] for v in m['reference_to_variant']) for i in range(3)]
        assert sum(counts)==sum(p[('by_task','safety','timeout')[j]])
        print('|',k,'|',' | '.join(f'{x:,}' for x in counts),'|')
    print()
    print('## 比较范围')
    print()
    print('同一模型权重、噪声尺度和五库。每组各 40 批，逐批核对原始任务、初态、槽号、道号、位姿、随机种子和卡序。额外使用价值网络、冻结风险网络、动作头、任务编号和步数，前 350 步按[预先登记的方向和预算](STEER_CN.md)修正均值，仍走原 0.9 限幅和 375 步时限。以下是乘倍数之前的整局平方预算使用量及乘倍数之后的单步最大修正长度，单位为各维的原标准差。')
    print()
    print('| 设置 | 平均平方用量 | 达到 0.25 上限的局数 | 最大单步长度 |')
    print('|---|---:|---:|---:|')
    for k,t in zip(ORDER[1:],LABEL[1:],strict=True):
        v=r['charges'][k]
        print(f"| {t} | {v['mean']:.5f} | {v['saturated']:,} | {v['peak']**.5:.3f} |")
    print()
    print(f"按库和任务分 25 层，层内同步重抽初态槽，共 37,530 个不同的库内槽。重抽 5,000 次，种子 {SEED}，五项最大标准化绝对偏差的临界倍数 {d['critical']:.6f}。只反映这份模型的评测抽样误差。")
    print()
    print('这是一种额外计算的推理策略。策略参数没有更新，不能据此认定训练加速。此前[离线换算](SENSITIVITY_SHIFT_RESULT_CN.md)使用训练开局分布和 350 步时限，与本页的评测分布和时限不同。')
    print()
    print('可核对[逐库汇总和配对区间](steerFive90.json)、[执行代码](steer_policy.py)、[原件核验](steer_panel.py)和[配对统计](steer_stats.py)。')


if __name__=='__main__':
    run(Path(sys.argv[1]))

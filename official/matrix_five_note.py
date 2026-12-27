"""Render descriptive and simultaneous estimates for the frozen mean-only controller."""
import json,sys
from pathlib import Path
from fixed_five import TASKS
from matrix_panel import PINS,LOCK,WRAP,verify,digest
from matrix_five_stats import ORIGINAL,ORDER,NAMES,PAIRS,SEED

LABEL=('原策略','两倍','三倍')
TASK=('大齿轮','16 毫米方销','12 毫米方销','8 毫米圆销','RJ45')


def run(root):
    source=root/'matrixFive92.json'
    r=json.loads(source.read_bytes())
    verify(r)
    assert r['protocol']==LOCK==digest(root/'MATRIX_FIVE_CN.md') and r['wrapper']==WRAP and r['operator']==PINS
    assert all(digest(root/k)==s for k,s in r['files'].items())
    d=r['stats']
    assert list(ORDER)==d['order']==r['order'] and d['primary']==NAMES[0]
    assert d['seed']==SEED and d['draws']==5000 and tuple(d['items'])==NAMES
    assert d['family']==2 and tuple(r['tasks'])==TASKS
    items=d['items']
    m=items[NAMES[0]]
    assert all(v['joint'][0]>0 for v in items.values())==d['passed']
    total=[r['totals'][k] for k in ORDER]
    p,q=total[1:]
    assert digest(root/'steerFive90.json')==r['previous_file']
    old=json.loads((root/'steerFive90.json').read_bytes())
    for k in ORDER[:2]:
        assert old['totals'][k]==r['totals'][k]
        assert all(a['models'][k]==b['models'][k] for a,b in zip(old['records'],r['records'],strict=True))
    base=items[NAMES[1]]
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
    print('# 五库实测，均值修正从两倍增到三倍')
    print()
    print(f"**三倍修正{status}。** 保持 72,000 轮策略及原噪声，两倍修正的成功率为 {rate(p)}，三倍为 {rate(q)}。三倍减两倍为 {n:+,} 局，差 {m['pp']:+.4f} 个百分点，两项同时 95% 区间 {ci(m)}。")
    print()
    print(f"三倍相对原策略为 {base['net']:+,} 局，差 {base['pp']:+.4f} 个百分点，区间 {ci(base)}。其中 RJ45 为 {base['by_task'][-1]:+d} 局，其他四项合计 {sum(base['by_task'][:-1]):+d} 局。原策略和两倍修正均复用[此前的五库结果](STEER_RESULT_CN.md)。")
    print()
    print(f"三倍相对两倍，RJ45 变化 {m['by_task'][-1]:+d} 局，其余四任务合计 {sum(m['by_task'][:-1]):+d} 局。安全失败变化 {m['safety']:+d} 局，纯超时变化 {m['timeout']:+d} 局。分项仅用于描述，不能单凭合计结果断言所有任务都受益。")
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
    print('## 三倍相对原策略的逐任务变化')
    print()
    print('| 任务 | 原策略 | 三倍 | 成功净增 | 安全失败变化 | 纯超时变化 |')
    print('|---|---:|---:|---:|---:|---:|')
    for j,k in enumerate(TASK):
        u,v=[x['by_task'][j]/20480 for x in (total[0],q)]
        delta=[q[n][j]-total[0][n][j] for n in ('by_task','safety','timeout')]
        assert sum(delta)==0 and delta[0]==base['by_task'][j]
        print(f"| {k} | {u:.3%} | {v:.3%} | {delta[0]:+d} | {delta[1]:+d} | {delta[2]:+d} |")
    print()
    print('三倍相对原策略的五库成功局数变化依次为 '+'、'.join(f'{v:+d}' for v in base['by_bank'])+'。')
    print()
    print('## 从两倍到三倍的逐局变化')
    print()
    print('| 任务 | 两倍 | 三倍 | 成功净增 | 安全失败变化 | 纯超时变化 |')
    print('|---|---:|---:|---:|---:|---:|')
    for j,k in enumerate(TASK):
        u,v=[x['by_task'][j]/20480 for x in (p,q)]
        change=[q[n][j]-p[n][j] for n in ('by_task','safety','timeout')]
        assert sum(change)==0 and change[0]==m['by_task'][j]
        print(f"| {k} | {u:.3%} | {v:.3%} | {change[0]:+d} | {change[1]:+d} | {change[2]:+d} |")
    print()
    print('五库按 8741、2454000、2454100、2454200、2454300 的顺序，成功局数变化依次为 '+'、'.join(f'{v:+d}' for v in m['by_bank'])+'。')
    print()
    print('下表按两倍结局分行、三倍结局分列。同一初态重复出现时保留每道结果。')
    print()
    print('| 两倍结局 | 成功 | 安全失败 | 纯超时 |')
    print('|---|---:|---:|---:|')
    for j,k in enumerate(('成功','安全失败','纯超时')):
        counts=[sum(v[j][i] for v in m['reference_to_variant']) for i in range(3)]
        assert sum(counts)==sum(p[('by_task','safety','timeout')[j]])
        print('|',k,'|',' | '.join(f'{x:,}' for x in counts),'|')
    print()
    print('## 比较范围')
    print()
    print('同一模型权重、噪声尺度和五库。每组各 40 批，逐批核对原始任务、初态、槽号、道号、位姿、随机种子和卡序。额外使用价值网络、冻结风险网络、动作头、任务编号和步数，前 350 步按[预先登记的方向和预算](MATRIX_FIVE_CN.md)修正均值，仍走原 0.9 限幅和 375 步时限。以下是乘倍数之前的整局平方预算使用量及乘倍数之后的单步最大修正长度，单位为各维的原标准差。')
    print()
    print('| 设置 | 平均平方用量 | 达到 0.25 上限的局数 | 最大单步长度 |')
    print('|---|---:|---:|---:|')
    for k,t in zip(ORDER[1:],LABEL[1:],strict=True):
        v=r['charges'][k]
        print(f"| {t} | {v['mean']:.5f} | {v['saturated']:,} | {v['peak']**.5:.3f} |")
    print()
    print(f"按库和任务分 25 层，层内同步重抽初态槽，共 37,530 个不同的库内槽。重抽 5,000 次，种子 {SEED}，两项最大标准化绝对偏差的临界倍数 {d['critical']:.6f}。这些区间只反映这份模型的评测抽样误差。五库多次复用，且两项参照结果已知。")
    print()
    print('这是一种额外计算的推理策略。策略参数没有更新，不能据此认定训练加速。此前[离线换算](MATRIX_RESULT_CN.md)使用训练开局分布和 350 步时限，与本页的评测分布和时限不同。')
    print()
    print('可核对[逐库汇总和配对区间](matrixFive92.json)、[执行代码](matrix_policy.py)、[原件核验](matrix_panel.py)和[配对统计](matrix_five_stats.py)。')


if __name__=='__main__':
    run(Path(sys.argv[1]))

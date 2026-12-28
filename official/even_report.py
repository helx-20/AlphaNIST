"""Integer certificates and forward-window data comparisons only."""
from pathlib import Path
import sys,json
from hashlib import sha256
from statistics import mean
from spread_report import metrics,TASKS

FIT='67adaa5e2ca7192916413a33e1dc5ba6c1cdafa4b7aebf539aff80e2c163a3b2'
NEXT='bc7a443022e95882de81977b9581cc08b2e65cc6cc5b478fc485597d2b152491'


def result(root,name,digest):
    p=(Path(root)/name).read_bytes()
    assert sha256(p).hexdigest()==digest
    return json.loads(p)


def table(m,k):
    rows=m[k]
    assert len(rows)==5
    for row in rows:
        for stage in ('by88','by92'):
            x=row[stage]['value']
            assert abs(x[0]-x[1]-x[5])<1.e-12
    return rows


def main(root):
    fit=result(root,'evenFit97.json',FIT)
    ev=result(root,'evenProfile97.json',NEXT)
    assert ev['certificate']==FIT and ev['metrics']==['all','early','next24','after32','timeout','rest']
    print("""# 保留历史分歧量后，贡献能分散到更多训练初态吗？

**可以，但效果因任务而异。** 在原库 88–92 千轮的记录上，原加份表 M 与新表 C 的总分歧率为 2.275% 和 2.262%，对应的等效初态数由 14,939 增至 19,717，增加 32.0%。前八步分歧对应的等效初态数增加 57.3%，但这类分歧率从 0.618% 降至 0.595%。RJ45 的总分歧反而更集中。

这里的分歧指从同一训练初态不放回抽两局，第一局失败、第二局成功。早败限于第一局在前八步内安全失败，其他失败含纯超时。将每槽的分歧率乘以目标份额，得到它对总体的贡献。等效初态数将这些贡献折算成同等集中程度的等量初态。下表使用已有原库轨迹，没有用新表训练策略。

## 两段后续训练记录

新表仅用 76–84 千轮的原库训练记录定份数。每任务保留所有原份并额外分配一倍份数，同时约束两类历史分歧量和加份槽数。两组都按五个任务各占两成，先合并所有初态再求等效数。等效数不是五个任务等效数之和。

| 千轮 | 表 | 总分歧率 | 前八步 | 其余 | 总等效数 | 前八步等效数 | 其余等效数 |
|---|---|---:|---:|---:|---:|---:|---:|""")
    for label,stage,j in [('76–84 拟合','fitted',0),('84–88','later',0),('88–92','later',1)]:
        for k in ('M','C'):
            rows=table(ev[stage],k)
            rates=[mean(r[('by88','by92')[j]]['value'][i] for r in rows) for i in (0,1,5)]
            slots=[metrics(rows,i)[j] for i in (0,1,5)]
            print('|',label,'|',k,'|',' | '.join([*(f'{a:.3%}' for a in rates),*(f'{a:,.0f}' for a in slots)]),'|')
    print("""
## 分开看任务

每格均为 M → C。分歧率在任务内计算。历史两类分歧量得到保证，后续记录不受这个保证约束。两窗五个任务里，只有大齿轮的早败分歧率都增加，其余四个任务都降低。

| 千轮 | 任务 | 前八步 | 其余 | 总分歧等效数 | 前八步等效数 | 其余等效数 |
|---|---|---:|---:|---:|---:|---:|""")
    for label,t in [('84–88','by88'),('88–92','by92')]:
        for j,name in enumerate(TASKS):
            data=[ev['later'][k][j][t] for k in ('M','C')]
            assert (data[1]['value'][1]>data[0]['value'][1])==(j==0)
            ratios=[' → '.join(f"{a['value'][i]:.3%}" for a in data) for i in (1,5)]
            counts=[' → '.join(f"{a['equiv'][i]:,.0f}" for a in data) for i in (0,1,5)]
            print('|',label,'|',name,'|',' | '.join(ratios+counts),'|')
    print("""
贡献向量余弦越高，两窗的分歧越集中在同一批初态。两张表各自固定，两窗又来自同一条训练曲线，不能当作独立复训。

| 任务 | 总分歧余弦 M → C | 前八步 M → C | 其余 M → C |
|---|---:|---:|---:|""")
    for j,name in enumerate((*TASKS,'五项合并')):
        rows=[ev['later'][k] if j==5 else [ev['later'][k][j]] for k in ('M','C')]
        pair=[' → '.join(f'{metrics(r,i)[3]:.3f}' for r in rows) for i in (0,1,5)]
        print('|',name,'|',' | '.join(pair),'|')
    print("""
## 76–84 千轮上的整数分配

[目标](EVEN_PLAN_CN.md)是压低两类分歧贡献分别按 M 的均值归一化后的平方和。两类合计降低，单类可以上升。比较可行上界和对偶下界，间隙为上界除以下界减一。相对 M 的降幅按新表上界与 M 下界计算。两列分歧变化按任务内历史分歧率的百分点计。

| 任务 | 加份初态数 M → C | 单槽份数上限 | 前八步变化 | 其余变化 | 目标降幅 | 上下界间隙 |
|---|---:|---:|---:|---:|---:|---:|""")
    for j,name in enumerate(TASKS):
        g=fit['audit'][j]
        u=g['integer'][1]
        assert min(g['slack'])>=0 and 0<g['floor']<=u<=g['history'][0]
        r=[ev['fitted'][k][j] for k in ('M','C')]
        a,b=[v['extra_slots'] for v in r]
        assert g['needed']==a and b-a==g['slack'][2]
        delta=[100*(r[1]['by88']['value'][i]-r[0]['by88']['value'][i]) for i in (1,5)]
        assert min(delta)>=-1.e-11
        print(f"| {name} | {a:,} → {b:,} | {g['cap']} | {delta[0]:+.6f} | {delta[1]:+.6f} | {1-u/g['history'][0]:.2%} | {u/g['floor']-1:.4%} |")
    print("""
两张表获得加份的槽数几乎相同，差别主要在具体名单和每槽的份数。结果支持对比两种集中程度下的训练效果，不能推出原始梯度方差、优化器更新误差或成功率已经改善。

[整数规划与约束](EVEN_PLAN_CN.md) · [拟合凭据](evenFit97.json) · [逐项汇总](evenProfile97.json) · [整数审计](even_budget.py) · [分窗复算](even_windows.py) · [有理数穷举测试](test_even_budget.py)""")

if __name__=='__main__':
    main(sys.argv[1])

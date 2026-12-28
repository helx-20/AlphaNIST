"""A data allocation report. No causal or training claim is inferred."""
from pathlib import Path
from statistics import mean
import math,sys
from even_report import result,table,metrics,TASKS

FIT='faea78c5840e7c09e533a293538b214ee161f00f01fea44708a48ef8d6a76760'
PROFILE='392150c2e93e022621a0dcde49b60e71c6f1ecf153f7f83f7ab66b0b2969bd9b'
COL=(1,5,0)


def amounts(rows,t):
    return [mean(r[t]['value'][i] for r in rows) for i in COL]


def ks(rows,t):
    return [metrics(rows,i)[int(t=='by92')] for i in COL]


def ratio(old,new,t):
    return [(b/a)**2*k/l for a,b,k,l in zip(amounts(old,t),amounts(new,t),ks(old,t),ks(new,t),strict=True)]


def main(root):
    fit=result(root,'minmaxFit97.json',FIT)
    q=result(root,'minmaxProfile97.json',PROFILE)
    assert q['certificate']==FIT and q['metrics']==['all','early','next24','after32','timeout','rest']
    later=q['later']
    for t in ('by88','by92'):
        for j in range(5):
            old,new=[[later[k][j]] for k in ('M','V')]
            assert max(ratio(old,new,t))<.786
            assert all(b>a for a,b in zip(ks(old,t),ks(new,t),strict=True))
    print("""# 在相近的成败分歧率下，让更多初态贡献训练数据

**在两个后续时窗、每个任务的三类指标上，贡献都更分散。** 88–92 千轮的原库记录中，换算成新表 V 后，总分歧率从 2.275% 略降到 2.239%，贡献的等效初态数从 14,939 增至 22,977，增加 53.8%。上一版分配中反而更集中的 RJ45，这次从 10,832 增至 13,818。

这些数描述现有记录按两种训练目标份额重算的差异。它们没有测量梯度方差。**新表能否让策略更少失败，要靠五库实训对照。**

## 同一份记录换两张表

同一训练初态不放回选两局，第一局失败、第二局成功记为一次分歧。第一局若在前八步内出现安全失败就归为早败，其余包括较晚的安全失败和纯超时。每个初态先保留一份，每个任务再加一倍。M 按历史分歧率加份，V 要求历史上两类分歧量都不降低，尽量压低两类及总分歧的贡献平方和相对 M 的最大比值。

两表均只用 76–84 千轮的原库训练记录定份数。后面两段已看过其他表的分析，属于同一训练曲线上的后续检查。等效数先合并全部初态的贡献 $x_i$ 再计算 $(\\sum x_i)^2/\\sum x_i^2$，其中贡献为目标份额乘以该槽的分歧率，五任务各占两成。

| 千轮 | 表 | 早败分歧率 | 其余分歧率 | 总分歧率 | 早败等效数 | 其余等效数 | 总等效数 |
|---|---|---:|---:|---:|---:|---:|---:|""")
    windows=[('76–84 拟合','fitted','by88'),('84–88','later','by88'),('88–92','later','by92')]
    for label,col,t in windows:
        for k in ('M','V'):
            rows=table(q[col],k)
            print('|',label,'|',k,'|',' | '.join([*(f'{v:.3%}' for v in amounts(rows,t)),*(f'{v:,.0f}' for v in ks(rows,t))]),'|')
    print("""
## 逐任务检查

每格按早败、其余、总分歧的顺序书写。第一列比值衡量 V 留下了 M 的多少分歧量，第二列衡量相同口径的贡献平方和，两者的分母都用这一窗的 M。最后一列只列总分歧的等效数。后续数据不再满足拟合时的全部约束，例如 8 毫米杆的前八步分歧率有所减少。

| 千轮 | 任务 | 分歧率 V/M | 贡献平方和 V/M | 总等效数 M → V |
|---|---|---:|---:|---:|""")
    for label,_,t in windows[1:]:
        for j,name in enumerate(TASKS):
            r,s=[[later[k][j]] for k in ('M','V')]
            relative=' / '.join(f'{b/a:.3f}' for a,b in zip(amounts(r,t),amounts(s,t)))
            square=' / '.join(f'{v:.3f}' for v in ratio(r,s,t))
            print(f'| {label} | {name} | {relative} | {square} | {ks(r,t)[-1]:,.0f} → {ks(s,t)[-1]:,.0f} |')
    print("""
## 历史分配的上下界

用原库 76–84 千轮记录。列出候选在三项中的最大比值上界，及同一问题的对偶下界。上界小于 1 且历史两类总量不降，故对应任务的三项历史等效初态数都至少增加到原来的「1 除以上界」倍。上下界分别向外取六位小数，间隙由未取整的上界除以下界减一。

| 任务 | 加份槽数 M → V | 目标下界 | 目标上界 | 间隙 | 三项历史等效数至少为原来的 |
|---|---:|---:|---:|---:|---:|""")
    for j,(name,g) in enumerate(zip(TASKS,fit['audit'],strict=True)):
        n=g['N']*fit['Q']
        assert 0<g['floor']<=g['upper']<n and min(g['slack'])>=0
        old,new=[q['fitted'][k][j] for k in ('M','V')]
        assert new['extra_slots']-old['extra_slots']==g['slack'][2]
        assert old['extra_slots']==g['needed']
        a=ratio([old],[new],'by88')
        assert all(x<=y*n<=z for x,y,z in zip(g['integer'][0],a,g['integer'][1]))
        least=math.floor(n/g['upper']*1000)/1000
        print(f"| {name} | {old['extra_slots']:,} → {new['extra_slots']:,} | {(g['floor']*10**6//n)/10**6:.6f} | {((g['upper']*10**6+n-1)//n)/10**6:.6f} | {g['upper']/g['floor']-1:.3%} | {least:.3f} 倍 |")
    print("""
[方案和证明](MINMAX_PLAN_CN.md) · [分配凭据](minmaxFit97.json) · [两窗汇总](minmaxProfile97.json) · [整数计算](minmax_budget.py) · [读数与复算](minmax_windows.py) · [小规模穷举](test_minmax_budget.py) · [只压低两项之和的上一版](EVEN_RESULT_CN.md)""")

if __name__=='__main__':
    main(sys.argv[1])

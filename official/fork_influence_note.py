"""Frozen cohorts, independent batches and signed variance gain diagnostics."""
from pathlib import Path
from hashlib import sha256
import json,sys

def pct(v):
    return f'{v:+.4%}'.replace('-','−')

p=Path(sys.argv[1])
d=json.loads((p/'influence76formal.json').read_bytes())
assert d['unique_workers']==384 and len(d['result'])==3
print("""# 少数分裂样本对方差估计的影响

固定 72,000 轮策略与同一份学习打分。按开局权重平方乘预期收益、除以预计剩余步数（下限 8）选源。三次采集用互不重复的仿真随机数，策略、分类器和标定数据相同。每次有 64 个双卡批次，按分裂时点 32、64、96、128 步等分。每卡从 3,840 个开局中选最多 24 个在该时点仍未结束的来源。结果是冻结策略的估计量，不能直接换算为成功率提升。

以下为看过结果后的敏感性分析。保留各次采集原来报告的区间和判断。负值表示相同仿真步数下估计的梯度方差下降。

## 整批删去

每次删去一个双卡批次，同时重算该时点的基准方差、基准时长、分裂收益和额外用时。四个时点继续等权。范围来自 64 次重算，不能当作置信区间。

| 原报告 | 对数 | 原估计 | 原同时 95% 区间 | 删一批的范围 | 删一批后不低于零的次数 |
|---|---:|---:|---:|---:|---:|""")
names={'head':('首次检验','FORK_HEAD_RESULT_CN.md'),'factor':('权重与时长分项','FORK_FACTOR_RESULT_CN.md'),'net':('排序方法比较','FORK_NET_RESULT_CN.md')}
rows=d['result']
for m,r in rows.items():
    title,url=names[m]
    f=p/(m+'76formal.json')
    assert sha256(f.read_bytes()).hexdigest()==r['original']
    a=json.loads(f.read_bytes())['statistics']['comparisons']['all'][r['label']]
    lo,hi=a['joint']
    print(f"| [{title}]({url}) | {r['n']:,} | {pct(r['net'])} | [{pct(lo)}, {pct(hi)}] | [{pct(r['lo'])}, {pct(r['hi'])}] | {r['nonnegative']} |")
print("""
## 删去贡献最大的几对

按实测带符号的方差收益由高到低删除。不补选，所有开局仍在分母里。第二列是删去的对数，保留占比按剩余带符号收益除以原收益计算。倒数第二列假设同时省下这些副本所占的步数，末列保留已付出的全部步数。此处刻意用到了事后信息，仅用于判断个别样本的影响。

| 原报告 | 前几对 | 保留收益 | 同时省下步数 | 保留原步数 |
|---|---:|---:|---:|---:|""")
for m,r in rows.items():
    for k,z in r['trim'].items():
        print(f"| {names[m][0]} | {k} | {z['retained']:.2%} | {pct(z['net'])} | {pct(z['paid_cost'])} |")
print("""
## 按终局分摊成本和收益

基准每开局步数为 C，基准方差为 V，额外用时为 D。对每类样本，按所有开局归一的额外步数和方差收益记作 d 和 g。取共同打平线 V/(C+D)，该类对净变化的贡献为 [Vd − (C+D)g] / (CV)。同一次采集内各项相加等于原估计。首次检验没有保存两路终局标记，故不作此项分解。

| 原报告 | 两路结局 | 对数 | 每步打平线 | 每步实测收益 | 净变化贡献 |
|---|---|---:|---:|---:|---:|""")
for m in ('factor','net'):
    r=rows[m]
    for k,label in [('both_success','均成功'),('one_failure','一成一败'),('both_failed','均失败')]:
        row=r['parts'].get(k)
        if row:
            print(f"| {names[m][0]} | {label} | {row['n']:,} | {r['break_even']:.2f} | {row['g']/row['d']:.2f} | {pct(row['net'])} |")
print("""
删掉极端样本改变了估计对象。即使没有单个批次决定方向，仍须考虑尾部稀疏、分类器和用于标定的样本固定、训练轨迹只有一条等限制。不能据此保证原区间的覆盖率，也不能在分裂之前按真实终局选择状态。

[结果与摘要](influence76formal.json) · [轨迹校验](fork_influence_data.py) · [公式](fork_influence.py) · [测试](test_fork_influence.py)""")

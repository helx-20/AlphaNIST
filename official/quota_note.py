"""Render a descriptive budget comparison from independently sampled one-shot ages."""
from pathlib import Path
import sys,json
import numpy as np
from quota_explore import analyze,PLANS,AGES
TASKS=('大齿轮','16 毫米插销','12 毫米插销','8 毫米插杆','RJ45')
LABELS=['/'.join(map(str,x)) for x in PLANS]


def fmt(x):
    return f'{x:+.4f}%' if abs(x)>1.e-12 else '0'


def bounds(y):
    return f'[{fmt(y[0])}, {fmt(y[1])}]'


def main(root):
    z=json.loads((root/'quota76.json').read_bytes())
    current=analyze(root/'expand76formal.json')
    assert set(z)==set(current)
    for k in z:
        if k in ('source','ages'):
            assert z[k]==current[k] or tuple(z[k])==current[k]
        else:
            np.testing.assert_allclose(z[k],current[k],atol=1.e-10,rtol=1.e-10)
    s=np.array(z['extra_steps'])
    p=np.array(z['cost_pct'])
    q=np.array(z['contrast_pct'])
    ci=np.array(z['band_6'])
    d=np.array(z['extra_by_age'])
    tasks=np.array(z['by_age_task'])
    assert q[0,0]<0. and ci[0,0,1]<0.<ci[0,1,1] and np.all(ci[1:,:,1]<0.)
    print('# 把较晚的分裂名额移到第 32 步')
    print(f"""
**同样多的副本，额外步数减少 {100*(1-s[2]/s[0]):.1f}%，原始梯度的方差指标再下降 {-q[1,0]:.4f}%。** 三组都把第 32 步的名额从 48 增至 96。按 Adam 固定分母缩放后，三组点估计也都改善，但考虑全部可能组合后，缩放结果的区间均含零。

这里复用[扩容试验](EXTEND_RESULT_CN.md)的 {z['paired_batches']} 个双卡批次、{z['openings']:,} 个候选开局。这些组合是在看到分时点结果后挑的，供下一轮设计使用。每批只做一次选择。四个名额依次对应一局已走 32、64、96、128 步。每个组合取相应批次已走完两条后缀的前若干名。

## 先合并成本和方差，再比较

C、V 为共同参照的每开局平均步数和梯度方差，D、G 为每开局的额外步数和节省的方差。先对四个时点等权汇总各量，表中两列用 (C+D)(V−G)/(CV)−1。负值表示固定总步数下预计方差更小。每对额外步数取两条后缀至首次终止的平均长度。

| 各时点每卡名额 | 实际副本数 | 额外步数 | 相对各取 48 的步数差 | 原始梯度 | 固定分母缩放 |
|---|---:|---:|---:|---:|---:|""")
    for i,label in enumerate(LABELS):
        print(f"| {label} | {z['copies'][i]:,} | {s[i]:,.1f} | {s[i]-s[0]:+,.1f} | {fmt(p[i,0])} | {fmt(p[i,1])} |")
    print("""
## 各组合减去各取 48 的结果

两个尺度都用各自的不分裂参照 CV 作分母。以下只对三组差、两个尺度共六项计算同时 95% 区间，未校正事后筛选。最后两列每次去掉一个双卡批次重算，并保持八层等权，报告 256 个点估计的范围。

| 名额 | 原始梯度与区间 | 固定分母缩放与区间 | 去一批，原始 | 去一批，缩放 |
|---|---:|---:|---:|---:|""")
    for i,label in enumerate(LABELS[1:]):
        cells=[fmt(q[i,j])+' '+bounds(ci[i,j]) for j in range(2)]+[bounds(x) for x in z['drop_one'][i]]
        print('| '+label+' | '+' | '.join(cells)+' |')
    print(f"""
沿用[原分层和成对重抽](EXTEND_DESIGN_CN.md)，每一层都有 32 个双卡批次。所有组合与参照共用 {z['reps']:,} 次重抽，最大绝对标准化偏差的 95% 分位数为 {z['critical']:.4f}。这里缩放只用第 72,000 轮的固定分母，无法代替实际的多轮优化器更新。

### 如果把可能试过的组合都算进去

每个时点可选 0、24、48、96 个名额。把 256 套组合中除各取 48 外的全部 255 套都与它比较，两个尺度合计 510 项。重抽方法和参照不变，临界倍数升至 {z['critical_510']:.4f}。下表只列相同的三组。这一补充涵盖了固定菜单内的重排，无法校正菜单之外的规则选择或后续训练波动。

| 名额 | 原始梯度，同时 95% 区间 | 固定分母缩放，同时 95% 区间 |
|---|---:|---:|""")
    wide=np.array(z['band_510'])
    assert (wide[:,0,1]<0.).all() and (wide[:,1,0]<0.).all() and (wide[:,1,1]>0.).all()
    for i,label in enumerate(LABELS[1:]):
        print(f'| {label} | {bounds(wide[i,0])} | {bounds(wide[i,1])} |')
    print("""
## 哪个时点贡献了差异

把两组合的 D、G 中点分别记为 D̄、Ḡ。各时点、各任务的变化按全部开局折算为 ΔD、ΔG，其贡献为 [(V−Ḡ)ΔD−(C+D̄)ΔG]/(CV)。各部分加总严格等于两组的总差，交叉项已平分。表中步数为未除开局数的合计。

| 名额 | 已走步数 | 副本数差 | 额外步数差 | 原始梯度贡献 | 缩放贡献 |
|---|---:|---:|---:|---:|---:|""")
    for i,label in enumerate(LABELS[1:]):
        for t,age in enumerate(AGES):
            a,b=tasks[i,t].sum(0)
            print(f'| {label} | {age} | {(PLANS[i+1][t]-48)*128:+,} | {d[i+1,t]-d[0,t]:+,.1f} | {fmt(a)} | {fmt(b)} |')
    print("""
第 128 步从 48 个名额减到 24 个，两种尺度都有节省。全部取消时，原始梯度这一项反而变差。第 64 步从 48 增到 96 的原始梯度收益在缩放之后接近零。这些分项共用了各自组合的中点，适合解释总差，不能单独当成每个时点的最优名额。

## 同一差异按任务拆开

每行合计为对应总差。分项的正负只作描述。

| 名额 | 尺度 | """+' | '.join(TASKS)+' | 合计 |')
    print('|---|---|'+'---:|'*6)
    for i,label in enumerate(LABELS[1:]):
        for j,metric in enumerate(('原始','缩放')):
            x=tasks[i].sum(0)[:,j]
            print(f'| {label} | {metric} | '+' | '.join(fmt(v) for v in np.r_[x,x.sum()])+' |')
    print("""
下一步要把第 8、16、24 步的实测收益和开销纳入设计，再用独立批次检验。这里不含同一局先后多次竞争、每次可用空道数或策略更新后的分布变化。方差变化百分比不能直接换成 PPO 学习速度或成功率。

[数据](quota76.json) · [计算](quota_explore.py) · [原始汇总](expand76formal.json) · [边界与逐项对照](test_quota_explore.py)""")

if __name__=='__main__':
    main(Path(sys.argv[1]))

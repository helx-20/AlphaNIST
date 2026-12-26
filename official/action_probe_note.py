"""Render the paired probability-variance/flip and the partial-endpoint validation panels."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np
from action_stats import probe,boot,MODES,WIDTHS

CN=dict(learned='预计净节省',risk='高风险',random='随机',middle='风险居中')


def load(root,kind):
    src=(root/(kind+'Samples85.json')).read_bytes()
    data=json.loads(src)
    expected=json.loads((root/(kind+'Stats85.json')).read_bytes())
    calc=(probe if kind=='probe' else boot)(data)
    assert dict(source=sha256(src).hexdigest(),actor=data['actor'],table=data['table'],**calc)==expected
    return data,calc


def show(v,mult=100.):
    q=v['interval']
    if q is None: return '不可估计'
    return f"{v['point']*mult:+.3f} [{q[0]*mult:+.3f}, {q[1]*mult:+.3f}]"


def fmt(a):
    return f"{int(a):,}"


def intervention(root):
    data,x=load(root,'probe')
    n=sum(int(a[2]) for row in data['blocks'] for a in row['raw'])
    assert n==sum(z[0] for g in x['groups'].values() for z in g['total'])
    m=x['groups']['middle']['total']
    flips=[100*row[1]/row[0] for row in m]
    assert len(x['comparisons'])==24 and all(t['interval'][0]<=0<=t['interval'][1] for t in x['comparisons'].values())
    print('# 从同一状态换动作，结果会变多少？')
    print()
    print(f"""冻结不分裂第 72,000 轮模型，共 {n:,} 个入选时刻，分成 384 个双卡批。每个时刻保留原路 A 和两条检验路 B、C。同一时刻三路配对计算。取规定时间内没有安全失败的成功为 1，其他为 0。

[事前方案](ACTION_PROBE_CN.md)给出了分组和估计量。A、B 换掉前 d 步策略噪声，随后用相同的随机扰动，各自依据当前状态算动作。C 与 B 使用同一段开头，随后独立。d=0 时 A、B 共享全部动作噪声，给出了即使没有换动作也会出现的结局差异。

**本批 24 项同时区间均含零。** 风险居中组在全程共用策略噪声时，已有 {flips[0]:.2f}% 的配对结局不同。只换首步为 {flips[1]:.2f}%，换前八步为 {flips[3]:.2f}%。锁定策略噪声仍未复现相同结局，不能把全部翻转归给动作。这里无法排除动作有效，也没有据此证明哪个动作更值得学。

## 换动作前后的差

翻转为 A、B 成败不一致的比例，单位是百分点。解释量按 10⁻³ 列，是 ½[(A−C)²−(B−C)²] 的均值乘一千。两者各自扣除同组选源的零步均值。解释量反映成功概率随前段动作变化的程度，不是成功率增量。理想克隆且后续随机性符合设计才有这个解释。

| 选源 | 换几步 | 时刻数 | 翻转增加及同时区间 | 成功概率解释方差 × 1,000 及同时区间 |
|---|---:|---:|---:|---:|""")
    for m in MODES:
        z=x['groups'][m]['total']
        for i,d in enumerate(WIDTHS[1:],1):
            key=f'{m}_{d}_'
            a,b=(x['comparisons'][key+k] for k in ('flip','explained'))
            print(f"| {CN[m]} | {d} | {fmt(z[i][0])} | {show(a)} | {show(b,1000.)} |")
    print(f"""
按选源分层，每层有放回重抽 96 个完整双卡批，同批的宽度和三路结果不拆开，种子 {x['seed']}。重抽一万次，24 项最大绝对标准化偏差的 95% 分位为 {x['critical']:.5f}。不同选源组里的入选状态本来就不同，不把组间差解释成换规则的因果收益。

## 未扣零步的计数

A 胜为 A 成功、B 失败。B 胜相反。A、C 是独立策略噪声的重复，B、C 只有开头相同。若零步仍出现大量 A、B 分歧，应谨慎解释归因。负值和跨零区间原样保留。

| 选源 | 步 | 时刻数 | A 失败 | A 胜 | B 胜 | AB 翻转 | AC 翻转 | BC 翻转 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
    for m in MODES:
        for d,z in zip(WIDTHS,x['groups'][m]['total'],strict=True):
            n,ab,ac,bc,fa,fb,fc,awin,bwin,both,*_=z
            assert ab==awin+bwin and fa==bwin+both and fb==awin+both
            print(f"| {CN[m]} | {d} | {fmt(n)} | {fmt(fa)} | {fmt(awin)} | {fmt(bwin)} | {100*ab/n:.3f}% | {100*ac/n:.3f}% | {100*bc/n:.3f}% |")
    print()
    print('翻转的两个方向都算在内，实际没有按事后成败挑动作。即便同时区间下界为正，也要看同预算续训成功率才能判断是否有训练收益。')
    print()
    print('[逐批计数](probeSamples85.json) · [统计量](probeStats85.json) · [配对验证](action_samples.py) · [重抽代码](action_stats.py)')


def calibration(root):
    d,z=load(root,'boot')
    raw=np.asarray(z['by_remaining'])
    sub=np.asarray(z['subsets'])
    n=raw[0,:,:,0].sum()
    assert (raw[:,:,:,0].sum((1,2))==n).all()
    print('# 两路都没有结束时，段末风险能否指出成败差？')
    print()
    print(f"""[对照方案](ACTION_TRAIN_CN.md)另取 96 个双卡批，共 {fmt(n)} 个入选时刻，均为风险居中选源，固定前八步独立动作。A、B 在前八步之后共用噪声，A、C 全程独立。只用本局首次终止。已结束的路直接用实际成败，未结束的用冻结风险网络的 1−p。两路分数之差为 X，最终二值成败之差为 Y。

正的 E[XY] 意味着方向有用。E[(X−Y)²]−E[Y²] 等于 E[X²]−2E[XY]，负值表示比直接预测零差更准。两者都按 10⁻³ 列出，不能当成成功率提升。方向一致不保证幅度合适。

| 共享方式 | 一对中未结束的路 | 对数 | 结局不同 | E[XY] × 1,000 | 均方误差变化 × 1,000 |
|---|---|---:|---:|---:|---:|""")
    labels=('AB 后段共享','AC 独立')
    for i,p in enumerate(('AB','AC')):
        for j,q in enumerate(('any_open','both_open')):
            line=sub[i,j]
            prefix=p+'_'+q+'_'
            a,b=(z['comparisons'][prefix+k] for k in ('cross','error_delta'))
            print(f"| {labels[i]} | {['至少一路','两路'][j]} | {fmt(line[0])} | {fmt(line[8])} | {show(a,1000.)} | {show(b,1000.)} |")
    print(f"""
两类样本有重叠。同批所有配对、时点共同重抽，种子 {z['seed']}，10,000 次重抽，八项同时 95% 临界倍数 {z['critical']:.5f}。在至少一路未结束的子集中，有一路已经结束时，实测成败也会提供信号。两路未结束的子集单独核对预测。

**在两路都未结束时，原幅度给得过大。** 两种后段方案的估计差和实测差平均乘积都为正，但用原幅度比直接预测零差误差更大。合并至少一路未结束的样本时方向反转，需要分开看实测成败和纯预测的贡献。

## 逐时点账目

| 共享方式 | 剩余步数 | 两路均未结束 | 只结束一路 | 两路均结束 | 未闭合对中方向正确 / 相反 / 零乘积 |
|---|---:|---:|---:|---:|---:|""")
    for label,r in zip(labels,raw,strict=True):
        for t,x in zip((8,16,24,32),r,strict=True):
            a,b,c=x[:,0]
            good,bad,zero=x[:2,4:7].sum(0)
            assert good+bad+zero==a+b
            print(f"| {label} | {t} | {fmt(a)} | {fmt(b)} | {fmt(c)} | {fmt(good)} / {fmt(bad)} / {fmt(zero)} |")
    print()
    print('相乘为零也包括两路最终成败相同的情况。冻结校验不等于训练中策略持续改变时的准确率。')
    print()
    print('[逐批计数](bootSamples85.json) · [统计量](bootStats85.json) · [段末测量](action_boot.py) · [重抽代码](action_stats.py)')

    from action_scale import main
    s=main(root)
    assert s==json.loads((root/'bootScale85.json').read_bytes())
    assert (raw[:,:,0,2]>2*raw[:,:,0,1]).all()
    print(f"""
## 两路未结束时缩小估计差

以下为已看过合计后的探索。只在两路都未结束时拟合，前 48 批按后段类型分别取 c=ΣXY/ΣX²，再限制在 0 到 1。后 48 批比较 cX、X 和 0。误差为预测最终两路成败差的均方误差，表中误差及差值均乘 1,000。系数固定，后段两种配对同时重抽 10,000 次，种子 {s['seed']}，四项同时临界倍数 {s['critical']:.5f}。

| 后段 | 系数 | 留出对数 | 猜零 | 原幅 | 缩小 | 缩小减原幅 | 缩小减猜零 |
|---|---:|---:|---:|---:|---:|---:|---:|""")
    for j,key in enumerate(('AB','AC')):
        comp=s['comparisons']
        orig=comp[key+'_scaled_minus_raw']
        zero=comp[key+'_scaled_minus_zero']
        assert orig['interval'][1]<0. and (zero['interval'][1]<0.)==(j==1)
        a,b,c=[1000.*x[j] for x in s['mse']]
        print(f"| {labels[j]} | {s['coef'][j]:.3f} | {fmt(s['held'][j][0])} | {a:.3f} | {b:.3f} | {c:.3f} | {show(orig,1000.)} | {show(zero,1000.)} |")
    print()
    print('两组缩小后都比原幅好。与猜零相比，独立后段略好，后段共享未分清。这里的 0 只代表不添加成功差，基础策略梯度仍保留。此项不改变四组事先定好的训练设置。')
    print()
    print('[缩放复算](action_scale.py) · [分批结果](bootScale85.json)')


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('probe','boot')
    (intervention if sys.argv[2]=='probe' else calibration)(Path(sys.argv[1]))

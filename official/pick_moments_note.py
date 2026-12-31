"""Rebuild the moment tradeoff table, averaging the two cards inside each independent pool."""
import json,sys
from pathlib import Path
import numpy as np
from pick_moments import digest,ARMS

NAMES=('等概率 R','按优势 W','只保均值 M','只保离差平方 Q','两者都保 C')


def check(root):
    d=json.loads((root/'pickMoments118.json').read_bytes())
    assert d['gram']==digest(root/'pickGram116formal.json') and d['program']==digest(root/'pick_moments.py')
    assert d['selector']==digest(root/'pick_select.py') and d['arms']==list(ARMS)
    gram=json.loads((root/'pickGram116formal.json').read_bytes())
    assert [(r['index'],r['rank'],r['source']) for r in d['rows']]==[
        (s['index'],j,p['features']) for s in gram['rows'] for j,p in enumerate(s['pools'])]
    assert len(d['rows'])==len(set(r['source'] for r in d['rows']))==192
    def x(k):
        return np.array([[z['values'][m][k] for m in ARMS] for z in d['rows']])
    cost=x('cost')
    gap=x('gap')
    assert np.max(gap)<2.e-5 and np.min(gap)>-1.e-9
    assert abs(cost[:,0]-1).max()<1e-10
    assert np.all(cost[:,1]<=cost[:,2]) and np.all(cost[:,2]<cost[:,3])
    assert np.all(cost[:,3]<cost[:,4]+1.e-6)
    assert abs(x('expected_shift')[:,[0,2,4]]).max()<1.e-8
    assert abs(x('share')[:,[0,3,4]]-.25).max()<1.e-9
    return {k:x(k).reshape(96,2,len(ARMS)).mean(1)
            for k in ('cost','share','shift','sd','keep','actual','gain','corrected')},float(gap.max())


def report(root):
    x,gap=check(root)
    a={k:v.mean(0) for k,v in x.items()}
    ratio=(1-a['cost'][2])/(1-a['cost'][1])
    print('# 从四倍候选池挑片段，只保均值代价多大')
    print()
    print(f'只保优势均值可保留按优势选样预期降幅的 {100*ratio:.2f}%。只保离差平方时，大部分降幅已经消失。这里比较的是抽签前能算出的选样目标，实际梯度、整轮更新和成功率需另测。')
    print()
    print('## 同一份数据，拆开两个约束')
    print()
    print('沿用 84 千轮训练策略的 96 个双卡池。每卡有 16,384 个 32 步片段，选 4,096 个。保均值指抽签前约束入选优势的期望均值等于全池均值。保离差平方指用全池均值作中心，入选离差平方和的期望等于全池的四分之一。单份已抽出的名单仍有随机误差。')
    print()
    print('| 选法 | 相对代价 | 降幅 | 预计留下离差平方 | 预计留下失败帧 | 实际留下失败帧 |')
    print('|---|---:|---:|---:|---:|---:|')
    for i,name in enumerate(NAMES):
        k=a['cost'][i]
        print(f"| {name} | {k:.4f} | {100*(1-k):.2f}% | {100*a['share'][i]:.2f}% | {100*a['keep'][i]:.2f}% | {100*a['actual'][i]:.2f}% |")
    print()
    print('选样分数 b 等于片段内开局权重均值乘优势离差平方和的平方根。各片段入选概率为 π，代价为 Σ(b²/π) 除以 4Σb²。均匀抽样为 1。失败帧只用来统计，没有参与拟合。')
    print()
    print(f'每卡的概率和为 4,096。下限取 1/8 与该片段最大原权重除以 11.16 中较大者。入选权重除以 4π。带约束的三种解相对各自对偶下界，归一化差距最大为 {gap:.2e}。')
    print()
    print('## 入选后仍按原办法重算优势')
    print()
    print('| 选法 | 标准差比 | 倍率 | 平移 | 平移的池间 5% 至 95% 分位 | 校正后离差平方份额 |')
    print('|---|---:|---:|---:|---:|---:|')
    for i,name in enumerate(NAMES):
        lo,hi=np.quantile(x['shift'][:,i],[.05,.95])
        print(f"| {name} | {a['sd'][i]:.4f} | {a['gain'][i]:.4f} | {a['shift'][i]:+.5f} | {lo:+.5f} 至 {hi:+.5f} | {100*a['corrected'][i]:.2f}% |")
    print()
    print('若全池标准化优势为 U，入选后为 倍率 × U + 平移。倍率是全池标准差除以入选标准差，两者均加 10⁻⁸。平移是全池均值减入选均值，再除以加 10⁻⁸ 后的入选标准差。这里还没有乘入每行权重。')
    print()
    print('最后一列对入选样本的离差平方乘 1/(4π) 后再除以全池离差平方和。每个片段的乘数与入选概率相乘恒为 1/4，因此这列的期望是 25%。这不保证经过重新标准化和多次截断的策略更新无偏。')
    print()
    print('各卡复用原抽签次序和偏移。先逐卡求比，再在每个双卡池内平均，最后在 96 个池之间取平均。分位数描述池间差异，没有用评测库选择概率。')


if __name__=='__main__':
    report(Path(sys.argv[1]))

"""Summarize the four half-noise points from one legacy training history."""
from pathlib import Path
import json,sys
import numpy as np


def show(data):
    assert data['seed']==137001 and data['draws']==5000 and data['slots']==37530
    assert data['trials']==102400 and data['ages']==[113000,114000,115000,116000]
    names=data['order']
    assert names==['quietfive113','trendfive114','trendfive115','trendfive116']
    assert all(data['scale'][n]==.5 for n in names)
    stages=np.stack([data['causes'][n] for n in names])
    assert stages.shape==(4,5,4) and (stages.sum(2)==20480).all()
    counts=stages.sum(1)
    scores=counts[:,0]
    assert scores[0]==102138
    items=data['items']
    def fmt(k):
        r=items[k]
        v=r['joint']
        return f"{r['pp']:+.4f} [{v[0]:+.4f}, {v[1]:+.4f}]" if v is not None else '不可估'
    def direction(k):
        ci=items[k]['joint']
        return '不可估' if ci is None else '上升' if ci[0]>0 else '下降' if ci[1]<0 else '尚不能分辨升降'
    gain=int(scores[-1]-scores[0])
    print('# 11.3 万轮后再训 3,000 轮，五成噪声下的趋势')
    print()
    comp=f'多成功 {gain} 局' if gain>0 else f'少成功 {-gain} 局' if gain<0 else '成功局数相同'
    print(f"**四点斜率{direction('slope')}。** 每千轮的成功率变化为 {fmt('slope')} 个百分点。第 116,000 轮成功率为 {scores[-1]/1024:.4f}%，比 113,000 轮{comp}。")
    print()
    targets='、'.join(f'{k:,}' for k,n in zip(data['ages'],scores,strict=True) if n==scores.max())
    print(f'四点中最高为 {targets} 轮的 {scores.max()/1024:.4f}%，失败 {102400-scores.max()} 次。99.9% 的门槛是每 102,400 局至多 102 次失败。')
    print()
    print('## 同一训练轨迹，固定评测条件')
    print()
    print('| 轮次 | 成功率 | 失败 | 超力 | 其他安全失败 | 纯超时 | 比起点挽回 | 比起点丢失 |')
    print('|---:|---:|---:|---:|---:|---:|---:|---:|')
    for i,(k,c,tag) in enumerate(zip(data['ages'],counts,names,strict=True)):
        n,a,b,t=c
        moved='— | —'
        if i:
            v=data['detail'][tag]
            assert v['gain']-v['loss']==n-scores[0]
            moved=f"{v['gain']} | {v['loss']}"
        print(f'| {k:,} | {n/1024:.4f}% | {102400-n} | {a} | {b} | {t} | {moved} |')
    print()
    print('## 五项同时比较')
    print()
    print('| 比较 | 净增成功，局 | 成功率变化及同时 95% 区间，百分点 |')
    print('|---|---:|---:|')
    for key,label in zip(('slope','first','second','last','late_early'),
                         ('每千轮斜率','114,000 减起点','115,000 减起点','116,000 减起点','后两点平均减前两点平均'),strict=True):
        print(f"| {label} | {items[key]['pp']*1024:+.1f} | {fmt(key)} |")
    print()
    print('## 各任务的失败局数')
    print()
    print('| 任务 | 113,000 | 114,000 | 115,000 | 116,000 |')
    print('|---|---:|---:|---:|---:|')
    for label,z in zip(('大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45'),stages.transpose(1,0,2),strict=True):
        print(f'| {label} | '+' | '.join(map(str,20480-z[:,0]))+' |')
    print()
    print('## 证据范围')
    print()
    print('这是同一份 112,000 轮模型按旧方法连续训练 4,000 轮的四个保存点。每个保存点只在测试时将策略自己的动作标准差乘 0.5。各模型在 9,600 个固定输入上的动作均值保持不变。训练过程没有使用缩放后的噪声。')
    print()
    print('四点用原仿真器、相同的五库初态、试次、随机种子和显卡顺序从头测试。斜率为四点等权直线斜率。五库共 37,530 个不同初态。按库和任务分层，同一初态整组配对重抽 5,000 次，种子 137001，五项共用一次最大标准化偏差校正。')
    print()
    print('113,000 轮因原噪声高分受到关注。区间仅估计固定训练轨迹上的初态抽样误差，未校正此前选点，不能据此推断其他训练种子的走势。旧训练包含失败前读档，选片段时按概率校正只能还原含读档的候选池。修正仿真器上的原始开局续训另列。')
    print()
    print('复核见 [逐库计数和配对结果](trend137.json) 及 [斜率与区间计算](trend_panel.py)。')


if __name__=='__main__':
    show(json.loads((Path(sys.argv[1])/'trend137.json').read_bytes()))

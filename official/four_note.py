"""Validate sign, margins and endpoint identities before rendering the two-clock comparison."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ORDER=('DR','F','XR','X4')
TITLE={'X4_F':'组合减仅提前四步','X4_XR':'组合减仅超力加权',
       'X4_DR':'组合减原组','F_DR':'仅提前四步减原组',
       'XR_DR':'仅超力加权减原组','interaction':'交互 (X4−F)−(XR−DR)'}
N=102400


def read(f,sha=None):
    raw=(HERE/f).read_bytes()
    if sha is not None:
        assert sha256(raw).hexdigest()==sha
    return json.loads(raw)


def extract(d):
    rows=np.stack([d['counts'][k] for k in ORDER])
    assert rows.shape==(4,6,5) and rows.min()>=0 and (rows.sum(1)==20480).all()
    for i,k in enumerate(ORDER[:-1]):
        flow=np.array(d['transfers'][k+'_to_X4'])
        assert flow.shape==(5,6,6) and flow.min()>=0
        np.testing.assert_array_equal(flow.sum(2).T,rows[i])
        np.testing.assert_array_equal(flow.sum(1).T,rows[-1])
    return rows.sum(2)


def format_interval(result,key,values):
    row=result['items'][key]
    expected=values*(100/N)
    np.testing.assert_allclose(row['pp'],expected,atol=1e-10)
    joint=np.asarray(row['joint'])
    np.testing.assert_allclose(joint,expected+np.array([-1,1])*result['critical']*row['se'],atol=1e-10)
    return f"{row['pp']:+.4f} [{joint[0]:+.4f}, {joint[1]:+.4f}]"


def parts(v):
    dr,f,xr,x4=v
    return dict(X4_F=x4-f,X4_XR=x4-xr,X4_DR=x4-dr,F_DR=f-dr,XR_DR=xr-dr,
                interaction=(x4-f)-(xr-dr))


def report(result,series):
    assert result['trials']==N and result['draws']==5000 and result['seed']==105408
    assert result['family']==len(result['items'])==36 and tuple(series)==(86,88)
    def bounds(k):
        return result['items']['mean_success_'+k]['joint']
    assert result['beats_both']==all(bounds(s)[0]>0 for s in ['X4_F','X4_XR'])
    lo,hi=bounds('interaction')
    assert (lo>0)==result['superadditive']
    mean=np.mean(list(series.values()),0)
    a,b=mean[3,0]-mean[1,0],mean[3,0]-mean[2,0]
    print('# 训练初态按超力加权，再从失败前四步重开\n')
    print(f'第 86 和 88 千轮，组合组 X4 平均每 102,400 局，相对只提前四步的 F 成功数变化 {a:+.1f} 局，'
          f'相对只加权的 XR 变化 {b:+.1f} 局。')
    print('**组合组同时超过两种单改组。**' if result['beats_both'] else '**未能确认组合组同时超过两种单改组。**')
    print('合用的成功增量高于两个单项相加。' if lo>0 else
          '合用的成功增量低于两个单项相加。' if hi<0 else '还不能判定合用与两个单项相加的效果有差异。')
    print('\n[比较方案](CONTACT_FOUR_CN.md) · [逐项重抽](fourFull105.json) · [86 千轮](fourPoint86.json) · [88 千轮](fourPoint88.json)\n')
    print('均从同一份第 84 千轮策略延长 4,000 轮。每个训练初态保留一份，按任务再分配七倍附加份数。'
          'DR 和 F 对所有失败等权，XR 和 X4 在分配时将超力计三次。DR 和 XR 提前八步，F 和 X4 提前四步。'
          '四组均只为第九步起的安全失败留档，有档时以一半概率重开。五库均从头评测，使用各模型原有推理噪声。\n')
    print('| 千轮 | 组别 | 成功率 | 失败 | 首步超力 | 2–5 步超力 | 6 步起超力 | 其他安全失败 | 纯超时 |')
    print('|---:|---|---:|---:|---:|---:|---:|---:|---:|')
    for k,mat in series.items():
        for m,row in zip(ORDER,mat,strict=True):
            assert row.sum()==N
            print(f'| {k} | {m} | {row[0]*100/N:.4f}% | {N-row[0]:,} | '+' | '.join(f'{v:,}' for v in row[1:])+' |')
    print('\n以下两列均以百分点计。正值分别表示成功增多、超力减少。若超力变成超时，只会改善第二列。\n')
    print('| 窗口 | 比较 | 成功率差及同时 95% 区间 | 超力减少及同时 95% 区间 |')
    print('|---|---|---|---|')
    for label,code,mat in [('两点平均','mean',mean),('第 86 千轮','at86',series[86]),('第 88 千轮','at88',series[88])]:
        wins=parts(mat[:,0])
        fewer=parts(-mat[:,1:4].sum(1))
        for k,name in TITLE.items():
            s=format_interval(result,code+'_success_'+k,wins[k])
            u=format_interval(result,code+'_fewer_force_'+k,fewer[k])
            print(f'| {label} | {name} | {s} | {u} |')
    print(f"\n按库、任务分层，同一初态的记录共同重抽 5,000 次。{result['family']} 项临界倍数 {result['critical']:.5f}。"
          '同一批初态用于多轮研究，区间只反映评测初态抽样。每组只训一次。设计时已看过 DR 和 F 的前四点，四点合计 F 多成功 152 局，其中 136 局在末点。这里仍保留两个单点。')
    if np.max([s[:,0].max() for s in series.values()])>=N-102:
        print('\n出现失败至多 102 次的点，仍须独立初态复核。')
    else:
        print('\n这些点都未达到 99.9%。')



def main():
    q=read('fourFull105.json')
    points={}
    for age in (86,88):
        f=f'fourPoint{age}.json'
        a=read(f,q['files'][f])
        assert a['at']==age*1000 and a['slots']==37530
        for name,sig in a['reference'].items():
            read(name,sig)
        points[age]=extract(a)
    report(q,points)


if __name__=='__main__':
    main()

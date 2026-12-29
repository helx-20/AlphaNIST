"""Validate sign, margins and endpoint identities before rendering either comparison."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ORDER=('MR','CR','DR','XR')
TITLE={'XR_DR':'加七倍时，超力加权 XR−DR','CR_MR':'加一倍时，超力加权 CR−MR',
       'interaction':'加权效果之差 (XR−DR)−(CR−MR)','XR_CR':'超力加权时，扩大加份 XR−CR',
       'DR_MR':'失败等权时，扩大加份 DR−MR','XR_MR':'两项一起改 XR−MR'}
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
        flow=np.array(d['transfers'][k+'_to_XR'])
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
    mr,cr,dr,xr=v
    return dict(XR_DR=xr-dr,CR_MR=cr-mr,interaction=(xr-dr)-(cr-mr),XR_CR=xr-cr,DR_MR=dr-mr,XR_MR=xr-mr)


def report(result,series,scaled):
    assert result['scaled']==scaled and result['trials']==N and result['draws']==5000
    assert result['family']==len(result['items'])==(12 if scaled else 24)
    assert result['seed']==105788+int(scaled) and list(series)==([88] if scaled else [86,88])
    setting='六成推理噪声' if scaled else '原推理噪声'
    machine='两对照复用同卡的第 3、5 库，另三库使用相同模型重测。七倍超力组和一倍超力组在该卡测五库。' if scaled else '五库设备顺序与原对照一致。'
    src='boostScaleCheck105.json' if scaled else 'boostFull105.json'
    print('# 额外份数和超力加权的交互，'+setting+'\n')
    if not scaled:
        ok=all(result['items']['mean_success_'+k]['joint'][0]>0 for k in ('XR_DR','interaction'))
        assert ok==result['amplified']
        print('两点均值支持加七倍后超力加权的收益扩大。\n' if ok else
              '两点均值没有同时通过加七倍组的加权收益和交互项两项检验，尚不能认为多加份会放大收益。\n')
    print(f'[事前方案](BOOST_DATA_CN.md) · [配对重抽结果]({src})\n')
    print('四组都允许从安全失败前八步重开。MR 与 CR 给原库加一倍，DR 与 XR 加七倍。'
          'MR 和 DR 对各类失败等权，CR 和 XR 按三倍计超力。每个点用同一批原始初态评测 102,400 次。'+machine+'\n')
    print('| 千轮 | 组别 | 成功率 | 失败 | 首步超力 | 2–5 步超力 | 6 步起超力 | 其他安全失败 | 纯超时 |')
    print('|---:|---|---:|---:|---:|---:|---:|---:|---:|')
    for k,mat in series.items():
        for m,row in zip(ORDER,mat,strict=True):
            assert row.sum()==N
            print(f'| {k} | {m} | {row[0]*100/N:.4f}% | {N-row[0]:,} | '+' | '.join(f'{v:,}' for v in row[1:])+' |')
    print('\n以下两列均以百分点计。正值分别表示成功增多、超力减少。若超力变成超时，只会改善第二列。\n')
    print('| 窗口 | 比较 | 成功率差及同时 95% 区间 | 超力减少及同时 95% 区间 |')
    print('|---|---|---|---|')
    for label,code,mat in [('两点平均','mean',np.mean(list(series.values()),0)),('第 88 千轮','end',series[88])]:
        if scaled and code=='mean':
            continue
        wins=parts(mat[:,0])
        fewer=parts(-mat[:,1:4].sum(1))
        for k,name in TITLE.items():
            s=format_interval(result,code+'_success_'+k,wins[k])
            u=format_interval(result,code+'_fewer_force_'+k,fewer[k])
            print(f'| {label} | {name} | {s} | {u} |')
    print(f"\n按库、任务分层，同一初态的记录共同重抽 5,000 次。{result['family']} 项临界倍数 {result['critical']:.5f}。"
          '同一批初态用于多轮研究，区间只反映评测初态抽样。每组只训一次。')
    if np.max([s[:,0].max() for s in series.values()])>=N-102:
        print('\n出现失败至多 102 次的点，仍须独立初态复核。')
    else:
        print('\n这些点都未达到 99.9%。')


def main(scaled):
    if scaled:
        q=read('boostScaleCheck105.json')
        assert q['scale']==.6 and tuple(q['codes'])==ORDER and q['slots']==37530
        report(q['secondary'],{88:extract(q['reasons'])},True)
    else:
        q=read('boostFull105.json')
        points={}
        for age in (86,88):
            f=f'boostPoint{age}.json'
            a=read(f,q['files'][f])
            assert a['at']==age*1000 and a['slots']==37530
            points[age]=extract(a)
        report(q,points,False)


if __name__=='__main__':
    assert sys.argv[1] in ('0','1')
    main(sys.argv[1]=='1')

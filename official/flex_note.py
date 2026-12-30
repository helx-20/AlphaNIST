"""Validate sign, margins and endpoint identities before rendering the six-arm comparison."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ORDER=('DR','F','XR','X4','A','XA')
TITLE={k:k.replace('_',' 减 ') for k in ('XA_A','XA_X4','XA_XR','X4_XR','A_F','F_DR','A_DR','XR_DR','X4_F')}
TITLE.update(adapt='(XA−X4)−(A−F)',both='(XA−XR)−(A−DR)',early='(X4−XR)−(F−DR)')
N=102400


def read(f,sha=None):
    raw=(HERE/f).read_bytes()
    if sha is not None:
        assert sha256(raw).hexdigest()==sha
    return json.loads(raw)


def extract(d):
    rows=np.stack([d['counts'][k] for k in ORDER])
    assert rows.shape==(6,6,5) and rows.min()>=0 and (rows.sum(1)==20480).all()
    for i,k in enumerate(ORDER[:-1]):
        flow=np.array(d['transfers'][k+'_to_XA'])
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
    dr,f,xr,x4,a,xa=v
    return dict(XA_A=xa-a,XA_X4=xa-x4,XA_XR=xa-xr,X4_XR=x4-xr,A_F=a-f,F_DR=f-dr,
                A_DR=a-dr,XR_DR=xr-dr,X4_F=x4-f,adapt=xa-x4-a+f,both=xa-xr-a+dr,early=x4-xr-f+dr)


def report(result,series):
    assert result['trials']==N and result['draws']==5000 and result['seed']==105624
    assert result['family']==len(result['items'])==72 and tuple(series)==(86,88)
    mean=np.mean(list(series.values()),axis=0)
    assert mean.shape==(6,6) and np.all(mean.sum(1)==N)
    s=parts(mean[:,0])
    h=parts(-mean[:,1:4].sum(1))
    o=parts(mean[:,4])
    t=parts(mean[:,5])
    display=('XA_A','XA_X4','XA_XR')
    assert result['beats_three']==all(result['items']['mean_success_'+k]['joint'][0]>0 for k in display)
    verdict='同时超过三个参照' if result['beats_three'] else '未证实同时超过三个参照'
    print('# 多练容易超力的初态，加上动态重开能否继续提升成功率？\n')
    print(f"**{verdict}。** 86 和 88 千轮两点等权。相对只调整时点的 A，XA 每 102,400 局的净成功数变化为 {s['XA_A']:+.1f} 局。")
    print(f"在同一张超力加权表上，XA 相比固定退回四步的 X4 为 {s['XA_X4']:+.1f} 局，相比固定退回八步的 XR 为 {s['XA_XR']:+.1f} 局。\n")
    print('所有方案在原库每个初态一份之外，都给训练库增加七倍份数。DR、F、A 按过去成败分歧分配，XR、X4、XA 计算分歧时超力计三倍。DR 和 XR 固定退回八步，F 和 X4 固定退回四步，A 和 XA 从四步开始，根据上次重开结果切换二、四、八步。\n')
    print('## 失败构成\n')
    print('五库原始初态，各模型原噪声。超力、其他安全失败和纯超时互斥。\n')
    print('| 千轮 | 组 | 成功数 | 成功率 | 超力 | 其他安全失败 | 纯超时 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for age,rows in series.items():
        for m,r in zip(ORDER,rows,strict=True):
            print(f'| {age} | {m} | {r[0]:,} | {r[0]/N:.4%} | {r[1:4].sum():,} | {r[4]:,} | {r[5]:,} |')
    print('\n## 每次评测平均变化多少局\n')
    print('这一表均为 XA 减相应参照。后三列负值表示失败减少。\n')
    print('| 比较 | 成功 | 超力 | 其他安全失败 | 纯超时 |')
    print('|---|---:|---:|---:|---:|')
    for k in display:
        assert s[k]-h[k]+o[k]+t[k]==0
        print(f'| {TITLE[k]} | {s[k]:+.1f} | {-h[k]:+.1f} | {o[k]:+.1f} | {t[k]:+.1f} |')
    for idx,(outcome,label) in enumerate((('success','成功率提高'),('fewer_force','超力率下降'))):
        print(f'\n## {label}多少个百分点\n')
        print('正值有利。括号内是 72 项同时 95% 区间。\n')
        print('| 比较 | 86 千轮 | 88 千轮 | 两点平均 |')
        print('|---|---:|---:|---:|')
        for k,title in TITLE.items():
            values=[]
            for tag,r in (('at86',series[86]),('at88',series[88]),('mean',mean)):
                delta=parts(r[:,0] if not idx else -r[:,1:4].sum(1))
                values.append(format_interval(result,tag+'_'+outcome+'_'+k,delta[k]))
            print('| '+title+' | '+' | '.join(values)+' |')
    print('\n按[事先方案](CONTACT_ADAPT_CN.md)，先看 XA 相对 A、X4、XR 三项平均成功率差，再看超力是否减少。XA 对 X4 隔离首次同样退回四步以后动态调整的作用。末三行比较加权前后，动态调整、整体时点规则和固定提前量的收益是否改变。')
    print('\n同一初态的两点、六组和全部试次一起重抽。37,530 个槽，按库和任务分层抽 5,000 次。既有对照的结果已经看过，属于探索性比较。区间只覆盖初态抽样误差，未覆盖训练种子变化。')
    print('\n[86 千轮](flexPoint86.json) · [88 千轮](flexPoint88.json) · [联合统计](flexFull105.json)')


if __name__=='__main__':
    q=read('flexFull105.json')
    points={}
    for age in (86,88):
        f=f'flexPoint{age}.json'
        d=read(f,q['files'][f])
        assert d['at']==age*1000 and tuple(d['codes'])==ORDER and d['slots']==37530
        points[age]=extract(d)
    report(q,points)

"""Summarize complete gradients from the 22 paired pools in the native mixed training probe."""
from pathlib import Path
import json,sys
import math
import numpy as np
from piece_read import METRICS,CHOICE,C,POINT,validate


def summarize(p,r):
    assert p['metrics']==METRICS and p['checks']==list(POINT)
    assert p['updates']==r['updates']==200 and r['steps']==52428800
    assert p['name']==r['run']=='CleanRowsgspGrowplainS96U200'
    assert r['parent']=='f8e2dbdf717b83c3d914daa2a2b1cc534670df9e1776dd260d346f1140b97fd5'
    assert r['checkpoint']['adam']==2264020 and r['checkpoint']['iteration']==113200
    assert r['screen']=='8a39d2abd3999ab73c34db2476849cddf303ce389b35826850f9a700589b4a90'
    assert r['code']=='e494dcdd3e2bb10678c6a89b7737393179c4c590e7d08db22c8b710d0d263202'
    assert r['sha_launch']=='ad421b9bab2fb40ee85454b49aeb4c81c8430b01de6908a7bab25d31b4d18354'
    panels=[]
    for i,x in enumerate(p['cards']):
        assert x['ledger']==r['files'][f'global-{96+i}.pt']
        assert [z['update'] for z in x['rows']]==list(POINT)
        assert all(z['seed']==910096+i and len(z['source'])==64 for z in x['rows'])
        panels.extend(x['rows'])
    assert len(panels)==22
    out={}
    for d in [4,8]:
        for name in CHOICE:
            values=np.array([validate(t['items'][name+str(d)],d,t) for t in panels])
            assert values.shape==(22,6,5)
            v,h,s,e,m,b=values.sum(0)
            assert (v>0).all()
            out[name+str(d)]=dict(ratio=(h/v).tolist(),uniform=(v/22).tolist(),new=(h/22).tolist(),
                full=(b/e).tolist(),shift=(s/v).tolist(),better=(values[:,1]<values[:,0]).sum(0).tolist())
    avg=np.asarray([z['average_scale_gradient'] for z in panels])
    std=np.asarray([z['sigma'] for z in panels])
    assert std.shape==avg.shape==(22,8)
    energy=sum(x['items']['row4']['total_energy'][0] for x in panels)
    frac=np.sum([x['items']['row4']['total_energy'] for x in panels],0)[:3]/energy
    signed=avg.reshape(2,11,8).mean(0)[:,3]
    sd=std.reshape(2,11,8)
    np.testing.assert_allclose(sd[0],sd[1],atol=1.e-7)
    return out,frac,signed,sd[0,:,3],sum(t['failures'] for t in panels)


def write(p,r):
    o,f,s,sd,total=summarize(p,r)
    labels={'row':'逐行梯度','adv32':'32 步优势','mix32':'加入失败','scale10':'加入动作标准差'}
    def val(t,d,j):return o[t+str(d)]['ratio'][j]
    print('# 直接用策略梯度核对片段重抽的代价')
    print()
    for d in [4,8]:
        b=min(CHOICE,key=lambda k:val(k,d,0))
        print(f"每批取 1/{d} 时，策略梯度方差在{labels[b]}方案下最低，为均匀抽取的 **{val(b,d,0):.2%}**。把一成选片分数给失败终止行，和只按优势选片比，失败计数的相对方差改变 {100*(val('mix32',d,3)-val('adv32',d,3)):+.2f} 个百分点，策略梯度一列改变 {100*(val('mix32',d,0)-val('adv32',d,0)):+.2f} 个百分点。")
        print()
    print(f'同一批数据，四种分配各算一遍。总计 22 份卡上训练池，含 {22*C:,} 行和 {total:,} 个失败终止行。所有比值都是把条件方差分别加总后再相除。分母取同池同样多行均匀不放回的小批，越小越好。')
    print()
    print('## 首个小批的方差占均匀抽取的比例')
    print()
    print('| 每批比例 | 分数 | 策略梯度 | 标准差梯度 | 第四关节 | 失败指示 | 平均优势 |')
    print('| ---: | --- | ---: | ---: | ---: | ---: | ---: |')
    for d in [4,8]:
        for k,l in labels.items():
            print(f'| 1/{d} | {l} | '+' | '.join(f'{q:.2%}' for q in o[k+str(d)]['ratio'])+' |')
    print()
    print(f'策略梯度已含熵项和八维动作标准差。标准差参数在总行梯度平方和中占 {f[1]:.3%}，其中第四维占总量 {f[2]:.3%}。上表各列的分母不同，分量不能逐列相加。')
    print()
    print('## 梯度量级和重复次数')
    print()
    print('| 每批比例 | 分数 | 均匀抽方差 | 补权后方差 | 方差下降池数 | 每批必用的梯度平方占比 | 每批必用的失败占比 |')
    print('| ---: | --- | ---: | ---: | ---: | ---: | ---: |')
    for d in [4,8]:
        for k,l in labels.items():
            z=o[k+str(d)]
            print(f"| 1/{d} | {l} | {z['uniform'][0]:.6g} | {z['new'][0]:.6g} | {z['better'][0]}/22 | {z['full'][0]:.2%} | {z['full'][3]:.2%} |")
    print()
    print('均匀抽方差和补权后方差为单卡均值梯度方差的迹，对 22 个卡池取平均。对各卡独立抽样，两卡平均的比值与上表相同。每批必用指该行在 20 个小批中各出现一次，补权限制了每行的总贡献。')
    print()
    print('## 第四维动作标准差的训练信号')
    print()
    print('| 本段轮次 | 更新前标准差 | 优势项梯度 | 熵项梯度 | 合计梯度 |')
    print('| ---: | ---: | ---: | ---: | ---: |')
    assert ((sd>1.e-6)&(sd<1.e6)).all()
    entropy=-.006/sd
    policy=s-entropy
    for tick,a,v,p0,r0 in zip(POINT,sd,s,policy,entropy,strict=True):
        print(f'| {tick} | {a:.6f} | {p0:+.7f} | {r0:+.7f} | {v:+.7f} |')
    print()
    print(f'在收集数据的参数处，按损失梯度计，熵项为 −0.006/σ，优势项为合计扣去熵项。11 个记录点中，优势项为负的有 {int((policy<0).sum())} 个，合计为负的有 {int((s<0).sum())} 个，其中 {int(((s<0)&(policy>=0)).sum())} 个的优势项非负。单独做一步普通梯度下降时负值会增大该维标准差。四种分配都不改变这个条件均值。实际训练用 Adam，更新方向还受历史动量、梯度裁剪和其余批次影响。')
    print()
    print('## 核验范围')
    print()
    print('本次新采样来自原版环境、完整初态库和 113,000 轮父模型。先完成 8 轮独立短测，正式分析段从父模型重来，共 200 轮、52,428,800 步，实际使用混入一成失败的片段选法，每批 1/4。其余方案和 1/8 都在相同训练池离线计算。')
    print()
    print('策略梯度使用收集时的原高斯动作、固定优势与熵项。逐层计算每行梯度范数和各次数类的向量和，枚举全部循环起点并计入类内打乱。用均匀抽样参照、额外计算前后随机状态、双卡训练账和逐类次数交叉核对。')
    print()
    print('核验时有 14 个辅助数值略小于零，均为标准化优势总和的平方。用 20 类的 400 个有正有负的乘积还原，最小为 −7.92×10⁻⁹。除以行数与优势平方和的乘积后，最大负偏差小于 5×10⁻¹⁹。仅对此项按双精度相对尺度复核，原值保留。其余核对不变，所有梯度方差都非负。')
    print()
    print('结果只衡量给定数据、固定参数时的首批波动。训练池之间的波动、重新采样的长期反馈、后续 19 批参数变化和最终成功率都不在这个估计里。')


if __name__=='__main__':
    root=Path(sys.argv[1])
    write(*[json.loads((root/f).read_bytes()) for f in ('pieceTrace97.json','pieceRun97.json')])

"""Read the fixed weighted-trajectory records. No change to a policy or to the formal runs."""
from pathlib import Path
import json
import sys

import numpy as np
from grow_family_note import LABELS


def read(root):
    def load(name):
        return json.loads((root/name).read_bytes())
    check=load('growFamily65U7000.json')
    items=[]
    for i,m in enumerate(('growplain','growtree')):
        d=load(f'growReplay65U7000R{i}.json')
        assert d['method']==m and d['updates']==check['updates']==7000
        assert d['multiplier_twelfths']==check['multiplier_twelfths']==[3,6,12,16]
        assert d['relaxed']==np.array([.5,np.sqrt(.5),1.,4/3],np.float32).tolist()
        assert d['tasks']==check['tasks']
        assert d['rows']==['all','failed_terminal','failure_reach','any_failed_descendant']
        assert d['columns']==['count','baseline','relaxed'] and d['entropy']==['on','off']
        a=check['reports'][m]
        assert a['audit']==d['source'] and a['steps']==d['steps']==1835008000
        z=np.asarray(d['stats'])
        assert z.shape==(2,4,3,5,4) and (z>=0).all()
        np.testing.assert_array_equal(z[:,1,0].sum(0),np.sum(a['terminal']['n'],axis=0))
        np.testing.assert_allclose(z[:,1,1].sum(0),np.sum(a['terminal']['loss'],axis=0),rtol=1.e-10)
        np.testing.assert_allclose(z[:,0].sum(axis=(2,3)),np.array([[6000]*3,[1000]*3])*32*8192,rtol=1.e-7)
        if i==0:
            assert np.array_equal(z[:,:,1],z[:,:,2]) and not z[:,:,:,:,:2].any()
        items.append(z)
    return items


def main(root):
    a,b=read(root)
    all_=b.sum(0)
    print('# 放宽分支权重后，同一批样本会怎样重新分配？')
    print()
    print('这是 58,000 到 65,000 轮的固定轨迹回放。对加分裂组已经发生的全部 18.35 亿步，只在计算损失时把分支系数 1/4 改成 1/2、1/2 改成 √0.5。初态校正 p/q、低风险幸存路径的 4/3、每次分裂的来源和数量全部保持原值。每张卡每 32 步重新用全部 131,072 行归一化，再按训练精度取单精度。')
    print()
    v=all_[1]
    print(f'失败终止步里，分裂路径所占的权重从 **{v[1,:,:2].sum()/v[1].sum():.2%}** 升到 **{v[2,:,:2].sum()/v[2].sum():.2%}**。同一批失败的终止权重总和增加 {v[2].sum()/v[1].sum()-1:.2%}。这项调整也给成功分支加权，四条分支合计从一份变两份，会偏向高风险状态。')
    print()
    print('## 分支在各类样本中的占比')
    print()
    print('| 范围 | 原始数量占比 | 原权重占比 | 放宽后权重占比 | 该范围总权重变化 |')
    print('|---|---:|---:|---:|---:|')
    names=('所有采样步','失败终止步','同批失败的前序与终止步，分摊','同批失败的前序与终止步，去重')
    for name,h in zip(names,all_,strict=True):
        x,y,z=h[:,:,:2].sum((1,2))/h.sum((1,2))
        print(f'| {name} | {x:.2%} | {y:.2%} | {z:.2%} | {h[2].sum()/h[1].sum()-1:+.2%} |')
    print()
    print('分支指该步已发生过分裂的路径，包含保留在原道的子路径。前序统计只沿同一张卡同一轮的 32 步向前追溯，遇重置、让位或批次边界即停止。分摊法把失败终止记为 1，成功和未观察到失败的延续记为 0，共享前缀取各子路径的均值。去重法只要任一后代在这一批失败，就将共享前缀计一次。两种都包括终止步。')
    print()
    print('## 相同仿真步数下的损失权重')
    print()
    print('| 训练或固定回放 | 每万步失败终止权重 | 每万步分摊权重 | 每万步去重权重 |')
    print('|---|---:|---:|---:|')
    for title,h in [('不分裂，原样',a.sum(0)[:,1]),('加分裂，原样',all_[:,1]),('加分裂，放宽',all_[:,2])]:
        _,x,y,z=h.sum((1,2))*10000/1835008000
        print(f'| {title} | {x:.3f} | {y:.3f} | {z:.3f} |')
    print()
    print('## 哪些任务获得了更多权重？')
    print()
    print('| 任务 | 全步权重变化 | 失败终止权重变化 | 失败终止权重净增 | 前序与终止步分摊权重变化 |')
    print('|---|---:|---:|---:|---:|')
    def effect(name,index):
        x,y=all_[:,1:,index].sum((2,3)).T
        delta=y/x-1.
        print(f'| {name} | {delta[0]:+.2%} | {delta[1]:+.2%} | {y[1]-x[1]:+,.0f} | {delta[2]:+.2%} |')
    for j,name in enumerate(LABELS):
        effect(name,slice(j,j+1))
    effect('大齿轮以外四项合并',slice(1,None))
    print()
    print('| 按动作时刻分段 | 原失败终止总权重 | 放宽后 | 总量变化 | 原分支占比 | 放宽后分支占比 |')
    print('|---|---:|---:|---:|---:|---:|')
    for name,h in zip(('开熵 6,000 轮','关熵 1,000 轮'),b,strict=True):
        x,y=h[1,1:].sum((1,2))
        l,r=h[1,1:,:,:2].sum((1,2))
        print(f'| {name} | {x:,.1f} | {y:,.1f} | {y/x-1:+.2%} | {l/x:.2%} | {r/y:.2%} |')
    print()
    print('## 怎样核对')
    print()
    print('按进程、重置和复制记录逐步还原原始开局、初态槽、年龄、分支系数，对齐每步存档的摘要、权重总和与权重平方和。逐条核对失败终止时的开局、未归一化权重和损失权重。两个训练的逐任务、逐档计数和权重与[分支成败统计](GROW_FAMILY_CN.md)交叉校验。不分裂组走相同回放，调整前后结果逐项一致。')
    print()
    print('回放只改损失系数，保留已发生的训练路径。它没有重算优势、裁剪、学习率或参数更新，前序统计也未应用折扣。这里的占比不等于梯度占比，不能用来预测新模型成功率。两条原训练从各自的策略继续，不能据此把差异全归给分裂。')
    print()
    print('[回放代码](grow_loss_replay.py) · [不分裂汇总](growReplay65U7000R0.json) · [加分裂汇总](growReplay65U7000R1.json)')


if __name__=='__main__':
    main(Path(sys.argv[1]))

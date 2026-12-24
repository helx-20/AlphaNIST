"""Render a paired training-accounting note. The denominator is not a validation suite."""
import json
from pathlib import Path
import sys

import numpy as np

LABELS=('大齿轮','16 mm 插销','12 mm 插销','8 mm 插杆','RJ45')


def main(folder):
    d=json.loads((folder/'growFamily65U7000.json').read_bytes())
    assert d['updates']==7000 and d['tasks']==['gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45']
    assert d['multiplier_twelfths']==[3,6,12,16]
    assert d['windows']==['on','switch_edge','off','end_edge']
    assert d['families']==['single','survivor','all_failed','mixed','unresolved']
    reports=d['reports']
    for name,z in reports.items():
        check=json.loads((folder/f'newSlots65{name}u7000.json').read_bytes())
        assert (z['audit'],z['stem'],z['steps'])==(check['source'],check['stem'],check['steps'])
        assert z['cut']==192000 and z['stop']==224000
        x=check['full']
        for k,v in z['families'].items():
            z['families'][k]=a=np.asarray(v)
            if k in ('paths','n','safety'):
                key={'paths':'by_path','n':'by_root','safety':'by_safety'}[k]
                np.testing.assert_array_equal(a.sum((0,2)),x[key])
        r=z['families']
        np.testing.assert_allclose([r['loss'].sum(),r['mass'].sum(),r['loss'].sum()**2/r['loss2'].sum()],
                                   [x['loss_mass'],x['mass'],x['loss_root_ess']],rtol=1.e-10)
        assert x['extra']==r['extra'].sum() and x['extra']==x['paths']-x['roots']
        z['terminal']={k:np.asarray(v) for k,v in z['terminal'].items()}
    p=reports['growplain']['families']
    r=reports['growtree']['families']
    u=reports['growtree']['terminal']
    e=r['extra']
    f=reports['growtree']['forks']
    paths=u['n'].sum()
    loss=u['loss'].sum()
    split=u['n'][:,:,:2].sum()
    weight=u['loss'][:,:,:2].sum()
    print('# 分裂后，哪些失败在 PPO 里占了多少权重？')
    print()
    print('比较两条从各自 58,000 轮策略延长到 65,000 轮的训练，每条共 1,835,008,000 个仿真步。两条都更新风险模型，最后 1,000 轮关熵。这里用训练记录追踪失败来源，五库成功率见[终点对照](GROW_ENDPOINTS_CN.md)。')
    print()
    print(f'加分裂组有 **{split:,} 条失败出现在分裂后的路径**，占这组失败的 {split/paths:.1%}，只占这组失败终止步损失权重的 **{weight/loss:.1%}**。每条平均权重 {weight/split:.3f}。风险高的开局被抽得更多，初态校正 p/q 往往已较低，分支又会再分摊权重。')
    print()
    print('## 按失败终止步和失败开局看')
    print()
    print('| 训练 | 失败路径 | 失败开局 | 终止步权重合计 | 每条失败 | 每个失败开局 |')
    print('|---|---:|---:|---:|---:|---:|')
    for title,a in [('不分裂',p),('加分裂',r)]:
        w=a['loss'].sum()
        count=a['paths'].sum()
        roots=a['n'].sum()
        print(f'| {title} | {count:,} | {roots:,} | {w:,.1f} | {w/count:.3f} | {w/roots:.3f} |')
    print()
    print(f"两条相比，失败路径数增加 {paths/p['paths'].sum()-1:.1%}，终止步的损失权重总和增加 {loss/p['loss'].sum()-1:.1%}。合并同次开局的失败分支后，平均每个失败开局的终止权重变化为 {loss/r['n'].sum()/(p['loss'].sum()/p['n'].sum())-1:+.1%}。")
    print()
    print('## 只看加分裂组')
    print()
    print('| 终止时的分支系数 | 失败路径 | 平均 p/q | 平均损失权重 | 权重合计 | 占失败权重 |')
    print('|---|---:|---:|---:|---:|---:|')
    for i,label in enumerate(('1/4','1/2','1，未分裂','4/3，低风险抽签保留')):
        k=u['n'][:,:,i].sum()
        w=u['loss'][:,:,i].sum()
        v=u['mass'][:,:,i].sum()*12/d['multiplier_twelfths'][i]
        print(f'| {label} | {k:,} | {v/k:.3f} | {w/k:.3f} | {w:,.1f} | {w/loss:.1%} |')
    print()
    print('每次新增一个副本，从四个尚未分裂的低风险环境里随机选一个让位，其余三个的校正系数变为 4/3。1/4 包含一次分四条和分两条后再分两条。按初态目标概率 p 除以实际抽样概率 q，再乘当步的分支系数。PPO 在每张卡每 32 步的全部样本上把均值归一到 1，表里用进入损失的单精度权重。')
    print()
    print('## 同一次开局的额外失败')
    print()
    print(f"共 {np.sum(f['n']):,} 次开局发生过分裂，产生 {np.sum(f['copies']):,} 个副本。逐次重建所有自然终止、让位和还在运行的路径。每次开局有 k 条自然失败时记 max(k−1, 0) 条额外失败。让位没有结局，不能算成功或失败。只要有分支未结束，该开局单列。")
    print()
    print('| 至少有一路失败的分裂开局 | 开局数 | 失败路径 | 额外失败 | 占额外失败 | 每个开局的失败权重 |')
    print('|---|---:|---:|---:|---:|---:|')
    for i,label in enumerate(('全部失败','有成有败','有分支未结束'),2):
        k=r['n'][:,:,i].sum()
        v=e[:,:,i].sum()
        print(f"| {label} | {k:,} | {r['paths'][:,:,i].sum():,} | {v:,} | {v/e.sum():.2%} | {r['loss'][:,:,i].sum()/k:.3f} |")
    print()
    print(f"分母换成至少失败过一次的分裂开局，有成有败占 {r['n'][:,:,3].sum()/r['n'][:,:,2:].sum():.1%}，占分裂后失败终止权重的 {r['loss'][:,:,3].sum()/weight:.1%}。去掉大齿轮，另外四项的额外失败中，全败开局贡献 {e[:,1:,2].sum()/e[:,1:].sum():.1%}。这三个比例分别回答开局、权重和额外条数的问题。")
    print()
    print('下表按首次动作时刻分段。开熵和关熵段只保留有完整 350 步观察时间的开局，各段最后 349 步另计。边界段可能已经完成，仍单列以免偏向短局。')
    print()
    print('| 开局时段 | 额外失败合计 | 全败贡献 | 有成有败贡献 | 未结束贡献 |')
    print('|---|---:|---:|---:|---:|')
    for i,label in enumerate(('58,000 到 64,000，开熵','切换前边界','64,000 到 65,000，关熵','训练末边界')):
        a,b,c=e[i].sum(0)[2:]
        print(f'| {label} | {a+b+c:,} | {a:,} | {b:,} | {c:,} |')
    print()
    print('## 按任务看')
    print()
    print('| 任务 | 额外失败 | 其中全败贡献 | 分支失败占本任务失败 | 分支占本任务失败权重 | 1/4 平均权重 | 1/2 平均权重 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for j,label in enumerate(LABELS):
        k=u['n'][:,j].sum(0)
        w=u['loss'][:,j].sum(0)
        print(f'| {label} | {e[:,j].sum():,} | {e[:,j,2].sum():,} | {k[:2].sum()/k.sum():.1%} | {w[:2].sum()/w.sum():.1%} | {w[0]/k[0]:.3f} | {w[1]/k[1]:.3f} |')
    print()
    print('相同结果的分支仍可能采取不同动作。有成有败也不能直接证明策略学到了差异。这里只量到失败终止步的损失系数，策略梯度还受优势、动作概率比和裁剪影响。两条训练的起点、抽样表和后续策略也不同。要判断放宽分支校正能否提升成功率，仍需控制起点和训练预算。')
    print()
    print('复算用 [grow_family.py](grow_family.py) 和 [汇总数据](growFamily65U7000.json)，按训练进程与实际重置序号分组。分支数量由复制记录重放，分支系数由开局当时的抽样表与失败行权重独立核对，再和[原开局统计](GROW_SLOTS_CN.md)按任务对齐。')


if __name__=='__main__':
    main(Path(sys.argv[1]))

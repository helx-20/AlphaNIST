"""Render the preregistered 11 by 11 results only after all 48 checkpoints agree."""
from pathlib import Path
from itertools import product
import sys,json
import numpy as np
from action_full import FILES,native
from action_effects import ORDER,EFFECTS,METHODS,AGES,RESULTS,NAMES,decide,SEED
from action_train_end import digest
from action_ledger_note import ledger,summarize

TEXT=('原分裂','不分裂','A 独立','B 共享','C 独立加成败差','D 共享加成败差')
TASKS=('大齿轮','16 毫米方销','12 毫米方销','8 毫米圆杆','RJ45')
HEAD=('D − 不分裂','D − A','C − A','D − B','D − C','B − A','交互项','A − 原分裂',
      'A − 不分裂','B − 不分裂','C − 不分裂')
KEYS=('mean','slope','shift')
LINES=((5,1),(5,2),(4,2),(5,3),(5,4),(3,2),(5,3),(2,0),(2,1),(3,1),(4,1))


def read(p):
    return json.loads(p.read_bytes())


def diffs(rates):
    assert rates.shape[:2]==(6,8)
    y=np.array([rates[i]-rates[j] for i,j in LINES])
    y[6]-=y[2]
    return y


def check(stats):
    assert stats['seed']==SEED==8541 and stats['family']==121
    assert stats['draws']==5000 and stats['strata']==25
    assert tuple(map(tuple,stats['order']))==ORDER and tuple(stats['outcomes'])==RESULTS
    assert tuple(stats['items'])==NAMES and stats['decisions']==decide(stats['items'])
    c=np.asarray(stats['counts'])
    assert c.shape==(3,5,48) and c.dtype.kind in 'iu' and c.min()>=0 and (c.sum(0)==20480).all()
    c=c.reshape(3,5,6,8)
    rates=c[0].sum(0)/1024.
    delta=diffs(rates)
    np.testing.assert_allclose(delta[6],delta[4]-delta[5],atol=1.e-10,rtol=0.)
    assert tuple(EFFECTS)==('D_plain','D_A','C_A','D_B','D_C','B_A','interaction','A_sprint',
                            'A_plain','B_plain','C_plain')
    for i,m in enumerate(EFFECTS):
        d=delta[i]
        expect={str(a):q for a,q in zip(AGES,d,strict=True)}
        expect.update(mean=d.mean(),slope=np.polyfit(np.arange(8),d,1)[0],shift=d[4:].mean()-d[:4].mean())
        for name,val in expect.items():
            v=stats['items'][m+'_'+name]
            assert np.isfinite(val) and abs(val-v['pp'])<1.e-10 and 0<=v['se']<np.inf
            if v['se']>1.e-11:
                assert 0<stats['critical']<np.inf
                h=stats['critical']*v['se']
                lo,hi=v['joint']
                assert lo==v['pp']-h and hi==v['pp']+h
                tag='positive' if lo>0 else 'negative' if hi<0 else 'unresolved'
            else:
                tag='undefined'
                assert v['joint'] is None
            assert v['direction']==tag
    return c


def load(root):
    x=read(root/'actionFull80.json')
    stats=x['stats']
    c=check(stats)
    assert x['gate']==native.GATE and x['seal']==native.LOCK==digest(root/'ACTION_TRAIN_CN.md')
    assert x['files'][native.PRIOR]==FILES[native.PRIOR]==digest(root/native.PRIOR)
    assert len(x['files'])==9 and len(x['training'])==len(x['totals'])==48
    assert len({u['sha'] for u in x['training'].values()})==48
    both=[ledger(root,s) for s in (74,76)]
    balance=summarize(both)
    for i,k in enumerate(AGES):
        path=root/native.reference(k)
        assert digest(path)==x['files'][path.name]
        d=read(path)
        assert d['gate']==x['gate'] and d['seal']==x['seal'] and d['machine']=='original'
        assert d['pairs']==x['pairs'][str(k)] and d['trials']==102400 and d['slots']==37530
        assert d['tasks']==list(native.TASKS) and len(d['records'])==5 and d['ages']==[k]
        assert d['start']==72000 and len(d['pairs'])==15
        assert all(len(r['logs'])==len(r['models'])==6 for r in d['records'])
        assert d['order']==[native.label(m,k) for m in METHODS]
        for j,m in enumerate(METHODS):
            n=native.label(m,k)
            assert x['training'][n]==d['training'][n] and x['totals'][n]==d['totals'][n]
            row=x['totals'][n]
            assert row['success']==c[0,:,j,i].sum()
            for h,name in enumerate(('by_task','safety','timeout')):
                assert row[name]==c[h,:,j,i].tolist()
            if j>=2:
                rec=both[int(k>76)][1][m]
                t=d['training'][n]
                assert t['parent']==rec['parent'] and t['age']==1000*k
                if k in (76,80):
                    assert row['sha']==rec['model']['sha']==t['sha']
            for l,z in enumerate(METHODS[:j]):
                for h,name in enumerate(RESULTS):
                    y=c[h,:,j,i]-c[h,:,l,i]
                    r=d['pairs'][m+'_'+z][name]
                    assert r['net']==y.sum()==sum(r['by_bank'])==r['increases']-r['decreases']
                    assert r['by_task']==y.tolist()
    return stats,balance


def cell(v,d=3):
    b=v['joint']
    ci=(f"[{b[0]:+.{d}f}, {b[1]:+.{d}f}]" if b is not None else '不可估')
    return f"{v['pp']:+.{d}f} {ci}"


def outcome(stats,m):
    v=stats['decisions'][m]
    d=stats['items'][m+'_mean']['direction']
    if v['accelerating']:
        return '达到加速条件'
    if v['average']:
        return '平均领先，未证实加速'
    if d=='negative':
        return '平均落后'
    if d=='undefined':
        return '平均差区间不可估'
    return '平均差未分清'


def render(stats,book):
    c=check(stats)
    totals=c.sum(1)
    rates=totals[0]/1024.
    ix=stats['items']
    print('# 同状态分裂后，用两路成败差训练能提高成功率吗？')
    print()
    print(f"""**完整方案 D 与不分裂相比，{outcome(stats,'D_plain')}。** 八点平均成功率分别为 {rates[5].mean():.4f}% 和 {rates[1].mean():.4f}%，差 {cell(ix['D_plain_mean'],4)} 个百分点。每千轮斜率差为 {cell(ix['D_plain_slope'],4)} 个百分点。与新选源但不共享、不加成败差的 A 相比，D {outcome(stats,'D_A')}。

四条新线以及两条已有对照都从同一个 72,000 轮模型开始，各用 {book['A']['steps']:,} 个仿真步，训练保持开熵。开局风险表每 2,000 轮更新，各自在 76,000 轮保存再恢复。评测保留各自原始推理噪声，动作限幅 0.9，限时 15 秒。只计没有安全异常的成功，每个模型用同一批五库共 102,400 局。区间反映测试初态抽样，未包含重新训练的波动。

![成功率和配对差](action85.png)

## 四种干预与两条对照

| 组别 | 分裂选择 | 分裂后的第 9 步起 | 前 8 步策略项 |
|---|---|---|---|
| 不分裂 | 只重采样开局 | 各自独立 | 原优势 |
| 原分裂 | [原净收益打分](SPRINT_CN.md) | 各自独立 | 原优势 |
| A | 风险居中 | 各自独立 | 原优势 |
| B | 风险居中 | 共用标准高斯噪声 | 原优势 |
| C | 风险居中 | 各自独立 | 原优势加成败差 |
| D | 风险居中 | 共用标准高斯噪声 | 原优势加成败差 |

「风险居中」按冻结网络的 p(1−p) 排序。额外策略项为 ±4(U−V)，两路在 32 步段末未结束时用模型估计补齐。共享只在两路均未终止的时段生效，各路仍用自己的状态重算动作。六组的训练数据会随策略变化。A 减原分裂比较整套选源规则，名额实际使用量可能不同。

## 逐千轮成功率

| 千轮 | 不分裂 | 原分裂 | A | B | C | D | D 减不分裂，局 | D 减 A，局 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
    order=[1,0,2,3,4,5]
    for i,k in enumerate(AGES):
        y=totals[0,:,i]
        print(f'| [{k}](actionPoint{k}.json) | '+' | '.join(f'{q:.3f}%' for q in rates[order,i])+f' | {y[5]-y[1]:+,} | {y[5]-y[2]:+,} |')
    y=totals[0].mean(1)
    print('| 八点平均 | '+' | '.join(f'{q:.4f}%' for q in rates[order].mean(1))+f' | {y[5]-y[1]:+.2f} | {y[5]-y[2]:+.2f} |')
    print(f"""
## 哪一项有用

直接看加成败差的效果，独立后段用 C 减 A，共享后段用 D 减 B。单看共享则用 B 减 A 和 D 减 C。交互项为 (D−B)−(C−A)，正值表示共享后段下额外策略项的效果更大。

按[事先记录的判定方式](ACTION_TRAIN_CN.md)，下表给出点估计和同时 95% 区间。平均差、后半变化的单位是百分点，斜率差是百分点每千轮。后半变化为 77–80 千轮平均差减 73–76 千轮平均差。只有平均差下界大于零才称本次平均领先，另要求斜率差和后半变化的下界均大于零才称有加速证据。

| 比较 | 平均差 | 斜率差 | 后半变化 |
|---|---:|---:|---:|""")
    for i,m in enumerate(EFFECTS):
        print('| '+HEAD[i]+' | '+' | '.join(cell(ix[m+'_'+h],4) for h in KEYS)+' |')
    print(f"""
## 为什么不能直接把一成一败当成动作效果

- [物理对照](ACTION_DRIFT_CN.md)中，哪怕锁住八步策略动作，物体位置仍会分开。仅共用随机数不能消除其他变化。
- [冻结预测检查](ACTION_BOOT_RESULT_CN.md)发现，直接使用段末概率差的幅度往往偏大。实训仍用了原定幅度，没有用对照结果调参。
- [训练快照的预测检验](ACTION_SNAP_CN.md)按各段 39 个段末快照核对预测差与两路首次真实终止的成败差：原幅差普遍高估，乘冻结对照的缩放系数后才略好于直接猜零。
- 训练中附加项只有一部分来自当段已完整看到的成败。下表按各路前八步内的有效样本计。依赖预测的比例以附加项平方和为分母，变号比例以有效样本数为分母，均在重要性加权和裁剪前。[完整训练统计](ACTION_LEDGER80_CN.md)另列实际最终分歧。

| 组别 | 前八步有效样本 | 附加项平方和依赖预测 | 优势变号 |
|---|---:|---:|---:|""")
    from action_ledger_note import fraction,ratio
    for k in 'CD':
        a=book[k]
        g=a['total']
        print(f"| {k} | {a['credits']:,} | {fraction(g,True)} | {ratio(g['sign_reversals'],a['credits'])} |")
    print("""
## 成败差异来自哪些任务

描述性分解。每项为八个检查点平均每 20,480 局的净变化，失败数为负表示减少。每行的成功、安全失败、纯超时三项相加为零。分任务值不用于筛选方案。

| 比较 | 任务 | 成功 | 安全失败 | 纯超时 |
|---|---|---:|---:|---:|""")
    a=diffs(np.moveaxis(c,(2,3),(0,1)).astype(float)).mean(1)
    assert a.shape==(11,3,5) and not np.any(a.sum(1))
    for i in (0,1,2,3,4,5):
        assert abs(a[i,0].sum()/1024.-ix[EFFECTS[i]+'_mean']['pp'])<1.e-10
        for j,name in enumerate(TASKS):
            print(f'| {HEAD[i]} | {name} | '+' | '.join(f'{v:+.3f}' for v in a[i,:,j])+' |')
    print(f"""
## 逐点配对区间与复算

每库每任务内按初态槽有放回重抽。全部训练组和轮次共用重抽的槽，槽内道一起保留，按重抽局数还原每层比率。五库五任务共 25 层等权，37,530 个槽，种子 8541，共 5,000 次。全部 121 项用同一最大绝对标准化偏差临界倍数 {stats['critical']:.6f}。斜率按含截距直线拟合，不包含共同起点。逐项试验不能外推到其他训练种子或其他测试库。

| 比较 | 73 千轮 | 74 千轮 | 75 千轮 | 76 千轮 |
|---|---:|---:|---:|---:|""")
    for j in (0,4):
        if j:
            print('\n| 比较 | 77 千轮 | 78 千轮 | 79 千轮 | 80 千轮 |\n|---|---:|---:|---:|---:|')
        for i,m in enumerate(EFFECTS):
            print('| '+HEAD[i]+' | '+' | '.join(cell(ix[f'{m}_{k}']) for k in AGES[j:j+4])+' |')

    print("""
## 审计修订说明

76,000 轮起后四千轮的收尾审计中，warnloss 组只在最后一步参照比对处被拒：审计要求每条训练道首次更新的 32 步 CUDA 随机数状态链与两份冻结纯对照（SearchGrowplainS76U36、SearchGrowplainS76U4000）之一逐位相同。环境启动预收集状态表时消耗的 CUDA 随机数次数随接受率浮动，训练起始的随机状态因此有几种可能；该组 seed 77 道起于两份对照都没有出现的第三种状态。经 @helx-20 同意，另行固定 auditrenew80warnlossv1r2：仅在该步增加一种情形——两份 S76 纯对照都不匹配时，与上一代纯对照 QuadGrowplainS74U4000（control 臂、同一 IsaacLab 提交、同一状态表，4000 次更新）的同一 seed 道比对，仍要求 32 步 before/after 及更新前指纹逐位相同。其余审计模块、训练规则、抽样表和开局抽样均未改动；修订版审计重跑 warnbase、warntail、warnpair 三组所得回执与原先逐字节相同。本报告全部数字只依赖八点面板，不受这次修订影响。
""")
    print()
    print('[逐点原始计数与同时区间](actionFull80.json) · [五库核对](action_panel.py) · [重抽与斜率](action_effects.py) · [48 个模型复算](action_full.py) · [报告代码](action_note.py)')


if __name__=='__main__':
    render(*load(Path(sys.argv[1])))

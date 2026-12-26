"""Read-only combined audit of the zero-step records and two replica setups."""
from pathlib import Path
import sys
import json
import numpy as np
from action_samples import digest,MODES,ACTOR,TABLE
from action_null import COLUMNS

NAMES=('预计净节省','高风险','随机','风险居中')
TASKS=('大齿轮','16 毫米方销','12 毫米方销','8 毫米圆杆','RJ45')
LABEL={'Match':'原配置，间距 2 米','Local':'原点重合'}
ARM={'same_action':'锁实际动作','same_noise':'锁标准噪声'}


def load(root,name):
    return json.loads((root/name).read_bytes())


def prior(root):
    base=load(root,'probeSamples85.json')
    extra=load(root,'probeNull85.json')
    end=load(root,'probeCause85.json')
    assert end['source']==extra['source']==digest(root/'probeSamples85.json')
    assert end['null']==digest(root/'probeNull85.json')
    assert tuple(extra['columns'])==COLUMNS and tuple(end['modes'])==MODES
    assert len(base['blocks'])==len(extra['blocks'])==384
    for a,b in zip(base['blocks'],extra['blocks'],strict=True):
        assert a['index']==b['index'] and a['mode']==b['mode']
        assert max(b['max_abs'])==0.
        np.testing.assert_array_equal(np.asarray(a['sums'][0])[:,:7],np.asarray(b['counts'])[:,:7])
    x=np.asarray([b['counts'] for b in extra['blocks']]).reshape(96,4,5,-1).sum(0)
    y=np.asarray(end['counts'])
    assert y.shape==(4,5,4,3,3,3)
    np.testing.assert_array_equal(x[:,:,0],y.sum((2,3,4,5)))
    flip=y[:,:,:,:,0,1:].sum((3,4))+y[:,:,:,:,1:,0].sum((3,4))
    np.testing.assert_array_equal(x[:,:,[14,15,16,1]],flip.cumsum(2))
    assert (x[:,:,7:10]==0).all() and (x[:,:,10]==x[:,:,1]).all()
    return x,y


def inspect(root,key):
    f='drift'+key+'85.json'
    r=load(root,f)
    u=load(root,'shift'+key+'85.json')
    assert u['source']==digest(root/f) and u['tag']==r['tag']
    assert u['actor']==r['actor']==ACTOR and u['table']==r['table']==TABLE
    assert u['code']==r['source'] and len(r['proofs'])==32 and ('origin' in r)==(key=='Local')
    assert u['state_steps']==[0,1,4,8] and u['action_steps']==[1,2,4,8]
    for k in ARM:
        v=r['arms'][k]
        assert v['live'][0]==v['n']==sum(v['task_n'])
        for pair,p in u['arms'][k].items():
            table=np.asarray(p['initial_by_next'])
            assert p['n']==table.sum()==v['n'] and p['remaining']==v['live'][8]
            assert table[:,2].sum()==p['n']-v['live'][1]
            for col in ('held','cloud','vel'):
                assert p['fixed'][col][-1]==v['pairs'][pair][col][8]
            if k=='same_action':
                assert all(a[1]==0 for a in v['pairs'][pair]['action'])
    return r,u


def report(root):
    x,y=prior(root)
    n=x.sum((0,1))
    print('# 首动作完全相同，两路何时开始分开？')
    print(f"""
[原对照](ACTION_PROBE_RESULT_CN.md)零步组 {n[0]:,} 对。原路 A 和副本 B 的首步策略均值、标准差、标准噪声及实际下发动作完全一致。两路都在原局期间，共享策略噪声计数合计 {n[11]:,} 步，与逐对首次终止时刻吻合。后续每一步会根据自己的状态重新计算动作，原记录只保存首步动作与共享计数。

仍有 **{n[1]:,} 对**最后一成一败。下表把这些分歧按两路中较早一次结束的时刻累计，不能据此判定物理状态第一次不同的时刻。独立重试指 A 和 C。

| 入选方式 | 配对数 | 成败不同 | 独立重试不同 | 第 1 步内 | 前 8 步内 | 前 32 步内 | 前 64 步内 |
|---|---:|---:|---:|---:|---:|---:|---:|""")
    for name,r in zip(NAMES,x.sum(1),strict=True):
        print(f'| {name} | '+ ' | '.join(f'{r[i]:,}' for i in (0,1,2,14,15,16,17))+' |')
    a,b=y[:,:,0,0,1,0].sum(),y[:,:,0,2,0,1].sum()
    assert a+b==n[14]
    print(f"""
第一步即有一路结束、另一侧最终成功的 {n[14]} 对均为安全失败。原道先失败 {a} 次，副本先失败 {b} 次。按前八步累计，相同口径为 {y[:,:,:2,0,1,0].sum()} 次和 {y[:,:,:2,2,0,1].sum()} 次。安全失败合并了几种异常，无法从原档恢复具体接触力或越界原因。风险居中选源中，RJ45 占 {x[3,4,0]:,}/{x[3,:,0].sum():,} 对，贡献该组 {x[3,4,1]:,}/{x[3,:,1].sum():,} 次成败分歧。

## 只走八步的物理核对

另做两次隔离检查，每种场景布置 16 个双卡批，短测各两批不计入。复用相同的批次编号和策略，固定按 p(1−p) 选源。每次将 A 同时复制给 B、C，随机选一种方式让三路共用实际动作，或者只共用同一串标准高斯噪声。任一路结束即停止对照，不用自动重置后的状态，不测最终成败，不为训练补标。原配置把 4,096 个世界按 2 米间隔摆放。诊断配置保留独立的物理世界编号，只将各自原点放在相同数值坐标。预跑和选择名单会受到场景布置影响，两种配置按汇总描述，不逐局强行配对。

下表中「初始差异」指被夹持件位置、固定件位置、关节位置或关节速度至少一项数值不同。位置先减去各自世界原点。无初始差异只表示四项对上，旋转、接触状态等仍可能不同。AB、AC 是原道与副本，BC 是两副本。三行源自同一批三路对照，不能相加作独立样本。第一步任一路结束包括同步结束。

| 布置 | 锁定量 | 道对 | 组数 | 第一步任一路结束 | 有初始差异 | 初始相同且走完第一步 | 其中走完第一步后不同 |
|---|---|---|---:|---:|---:|---:|---:|""")
    runs={k:inspect(root,k) for k in LABEL if (root/('shift'+k+'85.json')).exists()}
    assert set(runs)==set(LABEL)
    assert len({r['source'] for r,u in runs.values()})==1
    for key,(r,u) in runs.items():
        for arm in ARM:
            for pair in ('AB','AC','BC'):
                z=u['arms'][arm][pair]
                a=np.asarray(z['initial_by_next'])
                print(f"| {LABEL[key]} | {ARM[arm]} | {pair} | {z['n']:,} | {a[:,2].sum()} | {a[1].sum():,} | {a[0,:2].sum():,} | {a[0,1]:,} |")
    print("""
## 固定在三路都走完八步的组内看差距

每对先取两个被夹持件在各自世界的三个坐标中最大的绝对差，再取组内中位数，以毫米表示。动作取八维最大绝对差的中位数，单位为原策略输出。按时间列出同一批存活组。早停组的后续差距不可观测。

| 布置 | 锁定量 | 道对 | 组数 | 复制后，毫米 | 第 1 步后 | 第 4 步后 | 第 8 步后 | 第 2 步动作 | 第 8 步动作 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|""")
    for key,(r,u) in runs.items():
        for arm in ARM:
            for pair in ('AB','AC','BC'):
                z=u['arms'][arm][pair]
                f=z['fixed']
                vals=[a[2]*1000 for a in f['held']]+[f['action'][k][2] for k in (1,3)]
                print(f"| {LABEL[key]} | {ARM[arm]} | {pair} | {z['remaining']:,} | "+' | '.join(f'{n:.6g}' for n in vals)+' |')
    print()
    raw,local=(runs[k][1]['arms']['same_action']['AB'] for k in ('Match','Local'))
    a,b=(p['fixed']['held'] for p in (raw,local))
    m=np.asarray(local['initial_by_next'])
    assert int(m[1].sum())==0
    print(f"""**共同噪声无法让两路只在指定动作上有差别。** 即使锁定八步策略动作，原配置 AB 的位置差中位数也从第 1 步的 {a[1][2]*1000:.4f} 毫米增至第 8 步的 {a[3][2]*1000:.3f} 毫米。两个副本彼此也会分开，单靠原道和副本角色不同解释不了这个现象。

固定八步存活组中，只看被夹持件的位置，原配置锁动作的 AB 在复制后已有 {a[0][1]:,}/{a[0][0]:,} 组不完全相等。复制时差值最大 {1000*a[0][-1]:.3g} 毫米，中位数为零。第一步后有 {a[1][1]:,} 组位置不同。原点重合时，同一口径是复制后 {b[0][1]:,}/{b[0][0]:,} 组、第一步后 {b[1][1]:,} 组位置不同。

看全部锁动作的 AB，原点重合时，复制后四项全部对齐。走完第一步的 {m[0,:2].sum():,} 组里有 {m[0,1]:,} 组已经出现差异，差异按浮点值精确判断，可能极小。固定八步存活组的第 1、8 步位置差中位数为 {b[1][2]*1000:.3g} 和 {b[3][2]*1000:.3f} 毫米。两次汇总支持世界坐标对数值误差有影响，但原点重合仍有分歧。本对照没有单独识别接触求解、控制器内部状态或其他数值因素的作用，也不能把前表中的成败分歧归因于其中某一项。

因此，把两路最终一成一败直接当成「换这个动作能改变结局」的标签，会混入动作干预之外的变化。应保留零步对照，训练效果则由[同预算续训](ACTION_TRAIN_CN.md)的独立评测判断。""")
    print()
    print("""## 一步后的关节和求解器记录

锁定的是八维策略输出。检查所用 Isaac Lab 版本 2b21af59 的 NISTActionsCfg 和 RelativeJointPositionAction，七个臂关节使用相对位置指令。执行时按当前关节角加缩放后的增量，夹爪用开关指令。即使高层动作一样，状态分开后关节绝对目标及接触力也可以不同。每个策略步用 0.04 秒，包含四个物理子步，这里没有逐子步记录。

下表只取锁定动作的三路仍在原局、走完第一步的组。每列按是否存在至少一个非零差值计数，不按严重程度筛选。复制后，关节位置、速度、求解器的上次加速度缓存 qacc_warmstart 以及首步动作均完全相同。

| 布置 | 道对 | 组数 | 第一步后关节位置不同 | 关节速度不同 | 求解器缓存不同 | 第二步策略均值不同 | 第二步动作不同 |
|---|---|---:|---:|---:|---:|---:|---:|""")
    for key,(r,u) in runs.items():
        for pair in ('AB','AC','BC'):
            v=r['arms']['same_action']
            z=v['pairs'][pair]
            fields=('joints','vel','warm','mean','action')
            assert all(z[k][0][1]==0 and z[k][1][0]==v['live'][1] for k in fields)
            assert z['action'][1][1]==0
            print(f"| {LABEL[key]} | {pair} | {v['live'][1]:,} | "+' | '.join(f'{z[k][1][1]:,}' for k in fields)+' |')
    print()
    print('缓存差异是在物理推进后看到的。仅凭该帧无法区分它是分歧的起因还是结果。这里的关节位置含夹爪，不据此计算七个臂关节的绝对目标差。')
    print()
    print('## 首帧复核')
    print()
    print('原点重合的第一次短测在首帧核验时停止，未产生测量数据。原间距的 262,144 个首帧参考分在新坐标下不再逐项相同。隔离版保留同一张开局抽样表和同一策略。每次单独重算两遍重合坐标下的全部首帧，两遍之差仍要求不超过 0.0001。正式批还须逐卡匹配新版短测首帧预测摘要。')
    print()
    print('| 进程种子 | 两遍最大差 | 和原配置的最大差 | 和原配置最大类差超过 0.0001 的槽数 |')
    print('|---|---:|---:|---:|')
    pilot=load(root,'shortLocal85.json')
    for i,record in enumerate(runs['Local'][0]['probes']):
        assert record['current']==pilot['probes'][i]['current'] and record['repeated']<=.0001
        print(f"| {record['seed']} | {record['repeated']:.6g} | {record['maximum']:.6g} | {record['changed']:,} |")
    print()
    print('首帧用的是旧的固定校验网络，不能据此推断训练中当前风险头有同样大小的偏差。此处只核对原点与数值差异，未用新布置生成任何训练或评测结果。')
    print()
    print('[零步原账](probeNull85.json) · [先结束原因](probeCause85.json) · [两种锁定方法](action_match.py) · [原点对照](action_origin.py) · [原配置](shiftMatch85.json) · [重合配置](shiftLocal85.json) · [分组核验](action_match_shift.py)')


if __name__=='__main__':
    report(Path(sys.argv[1]))

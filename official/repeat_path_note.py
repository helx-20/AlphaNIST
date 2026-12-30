"""Outcome-paired path diagnostics through the common observed horizon."""
from pathlib import Path
import json,sys
from ease_note import NAMES,TASKS


def make(src):
    x=json.loads((src/'diverge120formal.json').read_bytes())
    base=json.loads((src/'repeat120formal.json').read_bytes())
    assert x['proof']['phase']=='formal' and x['proof']['source']==base['proof']['source']
    g=x['rows']
    a,b=g['all'],g['flip']
    assert a['cross']==base['rows']['all']['repeat']
    assert a['n']==102400 and b['n']==base['rows']['all']['out'][1]
    assert a['state_first']+a['command_first']+a['no_change']==a['n']
    assert b['state_first']+b['command_first']==b['n']
    assert b['n']>0
    print(f"""# 同一份噪声、同一条首指令，轨迹在哪里分开

五库十万轮动态重开组，六成噪声。原样执行两次共 {a['n']:,} 对，{b['n']} 对一成一败，占全部试次 {100*b['n']/a['n']:.4f}%。这些一成一败的对照里，{b['state_first']} 对在执行指令还相同时，记录到的状态或受力已经有差别。把差异门槛提高到相对位置或手部位置差大于 0.01 毫米，或接触力读数差大于 5 牛，仍有 {b['prior_any']} 对。

完整 375 步随机数表逐批摘要相同，公共时段用到的随机数逐项相同。两遍首条动作逐项相同，此后模型根据各自观测继续操作。每对只比到较早一方结束的那一步，包含这一步。首次动作不同的那一步，动作先执行、状态后记录，那一步的状态不能用来说明差异早于动作。

## 两次观察到的先后次序

逐步比对八维执行指令、关节速度相对上限的比值、位姿、夹爪开度和装配接触力。表内“状态先变”只要求一项记录值不同。“动作先变”含同一步首次看到指令及步后状态都不同。执行指令始终相同可以与状态先变重叠。

| 分组 | 对数 | 状态先变 | 动作先变 | 两者始终相同 | 指令始终相同 | 较大差异先于指令 |
|---|---:|---:|---:|---:|---:|---:|""")
    for k,n in [('all','全部'),('flip','一成一败'),('ok','两次都成'),('both','两次都败'),('init','起点读数和整批观测一致'),('init_flip','其中一成一败'),('other','其他'),('other_flip','其中一成一败')]:
        d=g[k]
        print('| '+n+' | '+' | '.join(f'{d[z]:,}' for z in ['n','state_first','command_first','no_change','same_until','prior_any'])+' |')
    print(f"""
两次起点观测整批摘要一致的试次为 {a['init_observations']:,}。另查相对位置、欧拉角、夹爪相对抓取点的位置、夹爪开度、工件位置，长度项最大差 {a['start_max_mm']:.6g} 毫米，角度项最大差 {a['angle_max']:.6g} 弧度。两类记录都一样的 {g['init']['n']:,} 对中仍有 {g['init']['flip']} 对一成一败。这些记录未覆盖求解器全部内部状态，不能当作完整物理状态相同的证明。

## 一成一败的两次执行

前两列按第一次出现任何数值差计。后几列采用更高门槛，只算指令仍逐项相同的共同前段。位置取工件装配点相对目标位置的三维向量之差的长度。手部取手部抓取中心坐标。力取各次记录的装配接触力峰值之差的绝对值。三类可能重叠。

| 分组 | 对数 | 状态先变 | 首步状态已有差别 | 位置差 >0.01 毫米 | 手部差 >0.01 毫米 | 力差 >5 牛 | 位置或手部差 >1 毫米或力差 >50 牛 |
|---|---:|---:|---:|---:|---:|---:|---:|""")
    for k,n in [('flip','全部'),*((f'f{i}',NAMES[i]) for i in [1,5,2,3,4]),*((f't{i}',t) for i,t in enumerate(TASKS))]:
        d=g[k]
        print(f"| {n} | {d['n']} | {d['state_first']} | {d['bins']['sensor'][1]} | {d['prior_pos']} | {d['prior_hand']} | {d['prior_force']} | {d['prior_large']} |")
    print(f"""
一成一败的 {b['n']} 对中，{b['state_before_mean']} 对在模型输出均值和实际指令都尚未出现差别时，步后记录已经分开。共同前段最大位置差 {b['max_prior_mm']:.4g} 毫米，最大力差 {b['max_prior_f']:.4g} 牛。两次都成功的 {g['ok']['n']:,} 对中也有 {g['ok']['prior_any']:,} 对达到表中任一较低门槛。因此这些门槛只描述差异大小，不用来判定物理异常。

## 成败分歧的首次差异步数

从第一步开始计。这里跟踪到较早的结束时刻，包含两次执行动作不同后的阶段。每行各自找首次达到条件的步数，不要求不同指标谁先谁后。

| 条件 | 第 1 步 | 2–8 | 9–32 | 33–128 | 129–375 | 未发生 |
|---|---:|---:|---:|---:|---:|---:|""")
    for k,n in [('sensor','步后记录有差异'),('mean','模型均值有差异'),('command','执行指令有差异'),('position','相对位置差 >0.01 毫米'),('hand','手部位置差 >0.01 毫米'),('force','力差 >5 牛'),('at','任一装配力 >5 牛'),('n','较早一方结束')]:
        row=b['bins'][k]
        assert sum(row)==b['n']
        print('| '+n+' | '+' | '.join(str(s) for s in row[1:]+row[:1])+' |')
    print(f"""
两遍原样运行相邻时共 {g['adjacent']['n']:,} 对，其中 {g['adjacent']['flip']} 对一成一败。两遍之间先跑一次首步减半时共 {g['between']['n']:,} 对，其中 {g['between']['flip']} 对一成一败。两种次序轮流用于不同批次，不能从数差推断运行次序的影响。

## 对 99.9% 的含义

每个一成一败的试次对中，恰有一次失败。按两遍平均，这部分是 {b['n']/2:g} 次失败，另外 {g['both']['n']} 次来自两遍都失败。前者说明这个模型的实际表现对重复运行敏感。模型也可能学会选在这些扰动下更稳定的动作，不能把它们算成任何策略都躲不开的失败。后者也不能直接归咎于模型。要判断现实中是否存在同样的受力变化，还需要独立物理参照。

本表是对已采轨迹的补充描述，未用短测代替五库。复算材料为 repeat_path.py、test_repeat_path.py、diverge120formal.json、repeat120formal.json 和 repeat_path_note.py。""")


if __name__=='__main__':
    make(Path(sys.argv[1]))
